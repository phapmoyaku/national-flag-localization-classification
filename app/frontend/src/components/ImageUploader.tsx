import type { Sample } from "../types.js";
const {useEffect, useRef, useState} = React;

interface Props {
  samples: Sample[];
  file: File | null;
  busy: boolean;
  onImage: (file: File | null) => void;
  onPredict: (file: File) => Promise<boolean>;
  onReset: () => void;
}

function capture(video: HTMLVideoElement): Promise<File | null> {
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d")!.drawImage(video, 0, 0);
  return new Promise(resolve => canvas.toBlob(blob => resolve(blob ? new File([blob], "camera.jpg", {type: "image/jpeg"}) : null), "image/jpeg", 0.9));
}

export function ImageUploader({samples, file, busy, onImage, onPredict, onReset}: Props) {
  const [preview, setPreview] = useState("");
  const [sample, setSample] = useState("");
  const [error, setError] = useState("");
  const [drag, setDrag] = useState(false);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [scanning, setScanning] = useState(false);
  const video = useRef<HTMLVideoElement>(null);
  const revision = useRef(0);

  useEffect(() => {
    const url = file ? URL.createObjectURL(file) : "";
    setPreview(url);
    return () => { if (url) URL.revokeObjectURL(url); };
  }, [file]);

  useEffect(() => {
    if (!stream) return;
    if (video.current) video.current.srcObject = stream;
    const stop = () => stream.getTracks().forEach(track => track.stop());
    const leave = () => { stop(); setStream(null); setScanning(false); onReset(); };
    window.addEventListener("pagehide", leave);
    return () => { stop(); window.removeEventListener("pagehide", leave); };
  }, [stream, onReset]);

  useEffect(() => {
    if (!stream || !scanning) return;
    let cancelled = false;
    let timer: number;
    async function scan() {
      if (video.current?.videoWidth) {
        const frame = await capture(video.current);
        if (cancelled) return;
        if (!frame || !(await onPredict(frame))) {
          if (!cancelled) setScanning(false);
          return;
        }
      }
      if (!cancelled) timer = window.setTimeout(scan, 600);
    }
    scan();
    return () => { cancelled = true; window.clearTimeout(timer); };
  }, [stream, scanning, onPredict]);

  function select(next: File | null, sampleKey = "") {
    revision.current++;
    setError("");
    if (next && (!["image/jpeg", "image/png", "image/webp"].includes(next.type) || next.size > 12 * 1024 * 1024)) {
      setError("Hãy chọn ảnh JPG, PNG hoặc WebP tối đa 12 MB.");
      return;
    }
    setStream(null);
    setScanning(false);
    setSample(sampleKey);
    onImage(next);
  }

  async function chooseSample(item: Sample) {
    const token = ++revision.current;
    try {
      const response = await fetch(item.url);
      if (!response.ok) throw new Error();
      const blob = await response.blob();
      if (token === revision.current) select(new File([blob], item.key + ".png", {type: blob.type}), item.key);
    } catch {
      if (token === revision.current) setError("Không đọc được ảnh mẫu. Hãy chọn lại.");
    }
  }

  async function openCamera() {
    const token = ++revision.current;
    setError("");
    try {
      const media = await navigator.mediaDevices.getUserMedia({video: {facingMode: "environment"}, audio: false});
      if (token !== revision.current) { media.getTracks().forEach(track => track.stop()); return; }
      onReset();
      setStream(media);
      setScanning(true);
    } catch {
      if (token === revision.current) setError("Không mở được camera. Hãy kiểm tra quyền truy cập camera hoặc chọn ảnh từ máy.");
    }
  }

  async function takePhoto() {
    if (!video.current?.videoWidth) return;
    const token = ++revision.current;
    const photo = await capture(video.current);
    if (token === revision.current && photo) select(photo);
  }

  return <div className="column">
    <section className={"drop-zone" + (drag ? " drag" : "")}
      onDragOver={e => {e.preventDefault(); setDrag(true);}} onDragLeave={() => setDrag(false)}
      onDrop={e => {e.preventDefault(); setDrag(false); if (e.dataTransfer.files[0]) select(e.dataTransfer.files[0]);}}>
      {stream ? <div className="media-stage"><video ref={video} autoPlay muted playsInline aria-label="Ảnh trực tiếp từ camera"/></div>
        : file ? <div className="media-stage"><img alt="Ảnh quốc kỳ đã chọn" src={preview || undefined}/><span id="file-caption">{file.name}</span></div>
        : <div id="intro"><span className="camera-symbol" aria-hidden="true"><i/></span>
            <h2>Tải ảnh lên hoặc quét camera trực tiếp</h2>
            <p>Kéo thả ảnh có một lá cờ vào đây</p>
            <div className="separator">hoặc</div>
          </div>}
      <div className="actions">
        {stream ? <>
          <button className="button primary" onClick={takePhoto}>Chụp ảnh</button>
          {!scanning && <button className="button secondary" onClick={() => setScanning(true)}>Quét tiếp</button>}
          <button className="button secondary" onClick={() => { revision.current++; setStream(null); setScanning(false); onReset(); }}>Dừng camera</button>
        </> : <>
          <button className="button primary" onClick={openCamera}>Camera trực tiếp</button>
          <label className="button secondary file-picker">{file ? "Đổi ảnh" : "Chọn ảnh"}
            <input aria-label="Chọn ảnh quốc kỳ" type="file" accept="image/jpeg,image/png,image/webp"
              onChange={e => {const next = e.target.files?.[0]; e.target.value = ""; if (next) select(next);}}/>
          </label>
          {file && <button className="button secondary" onClick={() => select(null)}>Xóa ảnh</button>}
        </>}
      </div>
      {!file && !stream && <small>JPG, PNG hoặc WebP · Tối đa 12 MB</small>}
      {error && <p role="alert" className="notice">{error}</p>}
      {file && !stream && <button className="button primary predict" disabled={busy} onClick={() => onPredict(file)}>{busy ? "Đang nhận diện…" : "Bắt đầu nhận diện"}</button>}
    </section>
    <section className="card samples"><h2><span className="icon" aria-hidden="true">▦</span>Thử với ảnh mẫu</h2>
      <p className="subtle">Chọn một quốc kỳ chính diện để chạy thử mô hình.</p>
      <div className="sample-grid">{samples.map(s => <button key={s.key} className="sample" aria-pressed={sample === s.key} onClick={() => chooseSample(s)}>
        <img src={s.url} alt=""/><span>{s.name}</span>
      </button>)}</div>
    </section>
  </div>;
}
