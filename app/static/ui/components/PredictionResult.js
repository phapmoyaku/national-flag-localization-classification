function scoreText(value, probability) {
    return probability ? (value * 100).toFixed(2) + "%" : (value >= 0 ? "+" : "") + value.toFixed(3);
}
function ResultCard({ item, response, config, view }) {
    const probability = item.score_type === "softmax";
    const rows = view === "top3" ? item.classes.slice(0, 3) : item.classes;
    const standard = config.samples.find(s => s.key === item.country);
    const model = config.methods.find(m => m.key === item.method)?.name;
    return React.createElement("article", { className: "prediction" },
        React.createElement("div", { className: "result-head" },
            React.createElement("div", { className: "flag-thumb" },
                React.createElement("img", { src: standard?.url || item.crop, alt: standard ? "Quốc kỳ " + item.name : "Vùng cờ dự đoán" }),
                React.createElement("small", null, standard ? "Mẫu chuẩn" : "Vùng cờ")),
            React.createElement("div", null,
                React.createElement("small", null, "Qu\u1ED1c gia d\u1EF1 \u0111o\u00E1n"),
                React.createElement("h3", null, item.name),
                React.createElement("span", { className: "confidence" },
                    probability ? "Độ tin cậy" : "Điểm SVM",
                    " \u00B7 ",
                    scoreText(item.score, probability)))),
        view !== "top1" && React.createElement("section", { className: "ranking" },
            React.createElement("h4", null,
                probability ? "Xác suất theo quốc gia" : "Điểm SVM theo quốc gia",
                " ",
                view === "top3" ? "(Top 3)" : "(" + rows.length + " lớp)"),
            React.createElement("ol", { className: "rank-rows" }, rows.map(row => React.createElement("li", { key: row.country },
                React.createElement("span", null, row.name),
                probability && React.createElement("meter", { min: "0", max: "1", value: row.score, "aria-label": "Xác suất " + row.name }),
                React.createElement("b", null, scoreText(row.score, probability))))),
            !probability && React.createElement("p", { className: "score-note" }, "\u0110i\u1EC3m c\u1EE7a l\u1EDBp tr\u1EEB \u0111i\u1EC3m n\u1EC1n t\u1EA1i khung d\u1EF1 \u0111o\u00E1n.")),
        React.createElement("figure", null,
            React.createElement("img", { src: item.preview, alt: "Vị trí quốc kỳ " + item.name + " trong khung màu cam" }),
            React.createElement("figcaption", null,
                response.filename,
                " \u00B7 ",
                response.size.join(" × "),
                " px",
                React.createElement("br", null),
                "Khung (xmin, ymin, xmax, ymax) \u00B7 ",
                item.box.join(", "),
                " px")),
        React.createElement("aside", { className: "flag-info" },
            React.createElement("h4", null,
                "\u00DD ngh\u0129a qu\u1ED1c k\u1EF3 ",
                item.name),
            React.createElement("p", null, item.meaning || "Chưa có thông tin về ý nghĩa của quốc kỳ này."),
            item.source && React.createElement("a", { href: item.source, target: "_blank", rel: "noreferrer" }, "Ngu\u1ED3n th\u00F4ng tin \u2197")),
        React.createElement("div", { className: "result-meta" },
            React.createElement("span", null, model),
            React.createElement("span", null,
                "Suy lu\u1EADn ",
                item.elapsed_ms,
                " ms")));
}
export function PredictionResult({ config, data, view, busy, error, hasImage }) {
    return React.createElement("section", { className: "card result-card" },
        React.createElement("h2", null,
            React.createElement("span", { className: "icon green", "aria-hidden": "true" }, "\u2713"),
            "K\u1EBFt qu\u1EA3 nh\u1EADn di\u1EC7n"),
        React.createElement("div", { "aria-live": "polite", "aria-busy": busy },
            error && React.createElement("p", { className: "notice", role: "alert" }, error),
            !error && !data && React.createElement("div", { className: "empty-result" },
                React.createElement("span", { className: busy ? "spinner" : "empty-icon", "aria-hidden": "true" }, busy ? "" : "⚑"),
                React.createElement("strong", null, busy ? "Đang phân tích hình ảnh…" : "Chưa có kết quả nhận diện"),
                !busy && React.createElement("p", null, hasImage ? "Nhấn Bắt đầu nhận diện để xem kết quả." : "Tải ảnh lên, mở camera hoặc chọn một ảnh mẫu.")),
            data?.missing.map(text => React.createElement("p", { className: "notice", key: text }, text)),
            data?.results.map(item => React.createElement(ResultCard, { key: item.method, ...{ item, response: data, config, view } }))));
}
