import base64
from functools import lru_cache
from io import BytesIO
from time import perf_counter

from flask import Flask, jsonify, render_template, request, url_for
from PIL import Image, ImageOps, UnidentifiedImageError

from app.flag_database import load_catalog
from src.common.bbox import draw_box
from src.common.files import ROOT, WEIGHTS
from src.common.inference import load_predictor

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=12 * 1024 * 1024, CHECKPOINT_DIR=ROOT / "checkpoints",
                  FLAG_INFO=ROOT / "data" / "flag_info.json",
                  FLAG_DATABASE=ROOT / "instance" / "flags.sqlite3")
METHODS = {"hog_hsv_svm": "HOG + HSV + SVM", "mobilenetv2": "MobileNetV2", "resnet18": "ResNet-18"}
SAMPLES = {"vietnam": "Việt Nam", "laos": "Lào", "indonesia": "Indonesia", "thailand": "Thái Lan"}


@lru_cache(maxsize=3)
def cached_predictor(method, directory, version):
    return load_predictor(method, directory)


def page(method="mobilenetv2", **context):
    template = "_prediction_results.html" if request.headers.get("X-Result-Only") == "1" else "index.html"
    models = [
        dict(key=key, name=name, checkpoint=WEIGHTS[key],
             available=(app.config["CHECKPOINT_DIR"] / WEIGHTS[key]).is_file())
        for key, name in METHODS.items()
    ]
    available = [m["key"] for m in models if m["available"]]
    if request.method == "GET" and available and method not in available:
        method = available[0]
    config = dict(selected=method, methods=models, endpoint=url_for("predict_api"),
                  samples=[dict(key=key, name=name, url=url_for("static", filename=f"samples/{key}.png"))
                           for key, name in SAMPLES.items()])
    return render_template(template, config=config, methods=METHODS, selected=method, **context)


def failure(message, status, method="mobilenetv2"):
    if request.endpoint == "predict_api":
        return jsonify(error=message), status
    return page(method, error=message), status


@app.errorhandler(413)
def oversized(_error):
    return failure("Ảnh tải lên vượt giới hạn 12 MB.", 413)


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return page()
    return handle_upload()


@app.post("/api/predict")
def predict_api():
    return handle_upload()


def handle_upload():
    method = request.form.get("method", "")
    upload = request.files.get("image")
    if (method != "all" and method not in METHODS) or not upload:
        return failure("Hãy chọn phương pháp và tệp ảnh.", 400)
    try:
        with Image.open(upload.stream) as original:
            if original.format not in {"JPEG", "PNG", "WEBP"} or original.width * original.height > 24_000_000:
                return failure("Chọn ảnh JPG, PNG hoặc WebP tối đa 24 megapixel.", 400, method)
            image = ImageOps.exif_transpose(original).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
        return failure("Không đọc được ảnh. Hãy kiểm tra tệp đã chọn.", 400, method)
    catalog = load_catalog(app.config["FLAG_DATABASE"], app.config["FLAG_INFO"])
    results = []
    missing = []
    for key in METHODS if method == "all" else [method]:
        try:
            results.append(recognize(key, image))
        except FileNotFoundError as error:
            missing.append(str(error))
    status = 200 if results else 503
    if request.endpoint == "predict_api":
        cards = [prediction_card(item, image, catalog) for item in results]
        return jsonify(results=cards, missing=missing, size=image.size, filename=upload.filename), status
    return page(method, results=results, missing=missing, size=image.size,
                catalog=catalog, filename=upload.filename), status


def jpeg_preview(image, size):
    image.thumbnail(size)
    stream = BytesIO()
    image.save(stream, format="JPEG", quality=90)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def prediction_card(item, image, catalog):
    result = item["result"]
    info = catalog.get(result.country, {})
    ranked = sorted(result.class_scores.items(), key=lambda pair: pair[1], reverse=True)
    prefix = "data:image/jpeg;base64,"
    return dict(method=item["method"], elapsed_ms=item["elapsed_ms"], country=result.country,
                name=info.get("name_vi", result.country), meaning=info.get("meaning", ""),
                source=info.get("source", ""), score=result.score, score_type=result.score_type,
                box=result.box, preview=prefix + item["preview"],
                crop=prefix + jpeg_preview(image.crop(result.box), (280, 180)),
                classes=[dict(country=key, name=catalog.get(key, {}).get("name_vi", key), score=value)
                         for key, value in ranked])


def recognize(method, image):
    directory = app.config["CHECKPOINT_DIR"]
    checkpoint = directory / WEIGHTS[method]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Thiếu checkpoints/{checkpoint.name}. Chạy notebook của {METHODS[method]} hoặc tải trọng số đã huấn luyện.")
    stat = checkpoint.stat()
    predictor = cached_predictor(method, directory, (stat.st_mtime_ns, stat.st_size))
    start = perf_counter()
    result = predictor(image)
    elapsed_ms = round((perf_counter() - start) * 1000)
    annotated = draw_box(image, result.box)
    return dict(method=method, result=result, preview=jpeg_preview(annotated, (1200, 800)),
                elapsed_ms=elapsed_ms)
