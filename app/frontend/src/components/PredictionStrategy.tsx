import type { Method, View } from "../types.js";

interface Props {
  methods: Method[];
  method: string;
  onMethod: (key: string) => void;
  view: View;
  onView: (value: View) => void;
}

export function PredictionStrategy({ methods, method, onMethod, view, onView }: Props) {
  const options: [View, string, string][] = [
    ["top1", "Phân loại trực tiếp", "Hiển thị quốc gia có điểm cao nhất"],
    ["top3", "Hiển thị Top 3", "So sánh ba quốc gia có điểm cao nhất"],
    ["all", "Tất cả các lớp", "Xem điểm của từng quốc gia trong mô hình"],
  ];
  const missing = methods.filter(m => (method === "all" || method === m.key) && !m.available);
  return <section className="card settings">
    <h2><span aria-hidden="true" className="icon">⚙</span>Cách hiển thị</h2>
    <fieldset><legend className="sr-only">Số lớp hiển thị</legend>
      {options.map(([key, title, hint]) => <label className="option" key={key}>
        <input type="radio" name="view" value={key} checked={key === view} onChange={() => onView(key)} />
        <span><strong>{title}</strong><small>{hint}</small></span>
      </label>)}
    </fieldset>
    <div className="model-picker"><label htmlFor="method">Phương pháp nhận diện</label>
      <select id="method" value={method} onChange={e => onMethod(e.target.value)}>
        {methods.map(m => <option key={m.key} value={m.key}>{m.name}</option>)}
        <option value="all">So sánh cả ba mô hình</option>
      </select>
      {missing.length > 0 && <p className="checkpoint-note">Thiếu trọng số trong <code>checkpoints/</code> · {missing.map(m => m.checkpoint).join(", ")}</p>}
    </div>
  </section>;
}
