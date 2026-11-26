const { useEffect, useRef, useState } = React;
function capture(video) {
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    return new Promise(resolve => canvas.toBlob(blob => resolve(blob ? new File([blob], "camera.jpg", { type: "image/jpeg" }) : null), "image/jpeg", 0.9));
}
export function ImageUploader({ samples, file, busy, onImage, onPredict, onReset }) {
    const [preview, setPreview] = useState("");
    const [sample, setSample] = useState("");
    const [error, setError] = useState("");
    const [drag, setDrag] = useState(false);
    const [stream, setStream] = useState(null);
    const [scanning, setScanning] = useState(false);
    const video = useRef(null);
    const revision = useRef(0);
    useEffect(() => {
        const url = file ? URL.createObjectURL(file) : "";
        setPreview(url);
        return () => { if (url)
            URL.revokeObjectURL(url); };
    }, [file]);
    useEffect(() => {
        if (!stream)
            return;
        if (video.current)
            video.current.srcObject = stream;
        const stop = () => stream.getTracks().forEach(track => track.stop());
        const leave = () => { stop(); setStream(null); setScanning(false); onReset(); };
        window.addEventListener("pagehide", leave);
        return () => { stop(); window.removeEventListener("pagehide", leave); };
    }, [stream, onReset]);
    useEffect(() => {
        if (!stream || !scanning)
            return;
        let cancelled = false;
        let timer;
        async function scan() {
            if (video.current?.videoWidth) {
                const frame = await capture(video.current);
                if (cancelled)
                    return;
                if (!frame || !(await onPredict(frame))) {
                    if (!cancelled)
                        setScanning(false);
                    return;
                }
            }
            if (!cancelled)
                timer = window.setTimeout(scan, 600);
        }
        scan();
        return () => { cancelled = true; window.clearTimeout(timer); };
    }, [stream, scanning, onPredict]);
    function select(next, sampleKey = "") {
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
    async function chooseSample(item) {
        const token = ++revision.current;
        try {
            const response = await fetch(item.url);
            if (!response.ok)
                throw new Error();
            const blob = await response.blob();
            if (token === revision.current)
                select(new File([blob], item.key + ".png", { type: blob.type }), item.key);
        }
        catch {
            if (token === revision.current)
                setError("Không đọc được ảnh mẫu. Hãy chọn lại.");
        }
    }
    async function openCamera() {
        const token = ++revision.current;
        setError("");
        try {
            const media = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
            if (token !== revision.current) {
                media.getTracks().forEach(track => track.stop());
                return;
            }
            onReset();
            setStream(media);
            setScanning(true);
        }
        catch {
            if (token === revision.current)
                setError("Không mở được camera. Hãy kiểm tra quyền truy cập camera hoặc chọn ảnh từ máy.");
        }
    }
    async function takePhoto() {
        if (!video.current?.videoWidth)
            return;
        const token = ++revision.current;
        const photo = await capture(video.current);
        if (token === revision.current && photo)
            select(photo);
    }
    return React.createElement("div", { className: "column" },
        React.createElement("section", { className: "drop-zone" + (drag ? " drag" : ""), onDragOver: e => { e.preventDefault(); setDrag(true); }, onDragLeave: () => setDrag(false), onDrop: e => { e.preventDefault(); setDrag(false); if (e.dataTransfer.files[0])
                select(e.dataTransfer.files[0]); } },
            stream ? React.createElement("div", { className: "media-stage" },
                React.createElement("video", { ref: video, autoPlay: true, muted: true, playsInline: true, "aria-label": "\u1EA2nh tr\u1EF1c ti\u1EBFp t\u1EEB camera" }))
                : file ? React.createElement("div", { className: "media-stage" },
                    React.createElement("img", { alt: "\u1EA2nh qu\u1ED1c k\u1EF3 \u0111\u00E3 ch\u1ECDn", src: preview || undefined }),
                    React.createElement("span", { id: "file-caption" }, file.name))
                    : React.createElement("div", { id: "intro" },
                        React.createElement("span", { className: "camera-symbol", "aria-hidden": "true" },
                            React.createElement("i", null)),
                        React.createElement("h2", null, "T\u1EA3i \u1EA3nh l\u00EAn ho\u1EB7c qu\u00E9t camera tr\u1EF1c ti\u1EBFp"),
                        React.createElement("p", null, "K\u00E9o th\u1EA3 \u1EA3nh c\u00F3 m\u1ED9t l\u00E1 c\u1EDD v\u00E0o \u0111\u00E2y"),
                        React.createElement("div", { className: "separator" }, "ho\u1EB7c")),
            React.createElement("div", { className: "actions" }, stream ? React.createElement(React.Fragment, null,
                React.createElement("button", { className: "button primary", onClick: takePhoto }, "Ch\u1EE5p \u1EA3nh"),
                !scanning && React.createElement("button", { className: "button secondary", onClick: () => setScanning(true) }, "Qu\u00E9t ti\u1EBFp"),
                React.createElement("button", { className: "button secondary", onClick: () => { revision.current++; setStream(null); setScanning(false); onReset(); } }, "D\u1EEBng camera")) : React.createElement(React.Fragment, null,
                React.createElement("button", { className: "button primary", onClick: openCamera }, "Camera tr\u1EF1c ti\u1EBFp"),
                React.createElement("label", { className: "button secondary file-picker" },
                    file ? "Đổi ảnh" : "Chọn ảnh",
                    React.createElement("input", { "aria-label": "Ch\u1ECDn \u1EA3nh qu\u1ED1c k\u1EF3", type: "file", accept: "image/jpeg,image/png,image/webp", onChange: e => { const next = e.target.files?.[0]; e.target.value = ""; if (next)
                            select(next); } })),
                file && React.createElement("button", { className: "button secondary", onClick: () => select(null) }, "X\u00F3a \u1EA3nh"))),
            !file && !stream && React.createElement("small", null, "JPG, PNG ho\u1EB7c WebP \u00B7 T\u1ED1i \u0111a 12 MB"),
            error && React.createElement("p", { role: "alert", className: "notice" }, error),
            file && !stream && React.createElement("button", { className: "button primary predict", disabled: busy, onClick: () => onPredict(file) }, busy ? "Đang nhận diện…" : "Bắt đầu nhận diện")),
        React.createElement("section", { className: "card samples" },
            React.createElement("h2", null,
                React.createElement("span", { className: "icon", "aria-hidden": "true" }, "\u25A6"),
                "Th\u1EED v\u1EDBi \u1EA3nh m\u1EABu"),
            React.createElement("p", { className: "subtle" }, "Ch\u1ECDn m\u1ED9t qu\u1ED1c k\u1EF3 ch\u00EDnh di\u1EC7n \u0111\u1EC3 ch\u1EA1y th\u1EED m\u00F4 h\u00ECnh."),
            React.createElement("div", { className: "sample-grid" }, samples.map(s => React.createElement("button", { key: s.key, className: "sample", "aria-pressed": sample === s.key, onClick: () => chooseSample(s) },
                React.createElement("img", { src: s.url, alt: "" }),
                React.createElement("span", null, s.name))))));
}
