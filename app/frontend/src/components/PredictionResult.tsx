import type { Config, FlagPrediction, PredictionResponse, View } from "../types.js";

function scoreText(value: number, probability: boolean) {
  return probability ? (value * 100).toFixed(2) + "%" : (value >= 0 ? "+" : "") + value.toFixed(3);
}

function ResultCard({item, response, config, view}: {
  item: FlagPrediction; response: PredictionResponse; config: Config; view: View;
}) {
  const probability = item.score_type === "softmax";
  const rows = view === "top3" ? item.classes.slice(0, 3) : item.classes;
  const standard = config.samples.find(s => s.key === item.country);
  const model = config.methods.find(m => m.key === item.method)?.name;
  return <article className="prediction">
    <div className="result-head">
      <div className="flag-thumb"><img src={standard?.url || item.crop} alt={standard ? "Quốc kỳ " + item.name : "Vùng cờ dự đoán"} />
        <small>{standard ? "Mẫu chuẩn" : "Vùng cờ"}</small></div>
      <div><small>Quốc gia dự đoán</small><h3>{item.name}</h3>
        <span className="confidence">{probability ? "Độ tin cậy" : "Điểm SVM"} · {scoreText(item.score, probability)}</span>
      </div>
    </div>
    {view !== "top1" && <section className="ranking">
      <h4>{probability ? "Xác suất theo quốc gia" : "Điểm SVM theo quốc gia"} {view === "top3" ? "(Top 3)" : "(" + rows.length + " lớp)"}</h4>
      <ol className="rank-rows">{rows.map(row => <li key={row.country}>
        <span>{row.name}</span>
        {probability && <meter min="0" max="1" value={row.score} aria-label={"Xác suất " + row.name}/>}
        <b>{scoreText(row.score, probability)}</b>
      </li>)}</ol>
      {!probability && <p className="score-note">Điểm của lớp trừ điểm nền tại khung dự đoán.</p>}
    </section>}
    <figure><img src={item.preview} alt={"Vị trí quốc kỳ " + item.name + " trong khung màu cam"}/>
      <figcaption>{response.filename} · {response.size.join(" × ")} px<br/>Khung (xmin, ymin, xmax, ymax) · {item.box.join(", ")} px</figcaption>
    </figure>
    <aside className="flag-info"><h4>Ý nghĩa quốc kỳ {item.name}</h4>
      <p>{item.meaning || "Chưa có thông tin về ý nghĩa của quốc kỳ này."}</p>
      {item.source && <a href={item.source} target="_blank" rel="noreferrer">Nguồn thông tin ↗</a>}
    </aside>
    <div className="result-meta"><span>{model}</span><span>Suy luận {item.elapsed_ms} ms</span></div>
  </article>;
}

export function PredictionResult({config, data, view, busy, error, hasImage}: {
  config: Config; data: PredictionResponse | null; view: View; busy: boolean; error: string; hasImage: boolean;
}) {
  return <section className="card result-card"><h2><span className="icon green" aria-hidden="true">✓</span>Kết quả nhận diện</h2>
    <div aria-live="polite" aria-busy={busy}>
      {error && <p className="notice" role="alert">{error}</p>}
      {!error && !data && <div className="empty-result"><span className={busy ? "spinner" : "empty-icon"} aria-hidden="true">{busy ? "" : "⚑"}</span>
        <strong>{busy ? "Đang phân tích hình ảnh…" : "Chưa có kết quả nhận diện"}</strong>
        {!busy && <p>{hasImage ? "Nhấn Bắt đầu nhận diện để xem kết quả." : "Tải ảnh lên, mở camera hoặc chọn một ảnh mẫu."}</p>}
      </div>}
      {data?.missing.map(text => <p className="notice" key={text}>{text}</p>)}
      {data?.results.map(item => <ResultCard key={item.method} {...{item, response: data, config, view}} />)}
    </div>
  </section>;
}
