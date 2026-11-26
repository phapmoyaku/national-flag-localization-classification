export function PredictionStrategy({ methods, method, onMethod, view, onView }) {
    const options = [
        ["top1", "Phân loại trực tiếp", "Hiển thị quốc gia có điểm cao nhất"],
        ["top3", "Hiển thị Top 3", "So sánh ba quốc gia có điểm cao nhất"],
        ["all", "Tất cả các lớp", "Xem điểm của từng quốc gia trong mô hình"],
    ];
    const missing = methods.filter(m => (method === "all" || method === m.key) && !m.available);
    return React.createElement("section", { className: "card settings" },
        React.createElement("h2", null,
            React.createElement("span", { "aria-hidden": "true", className: "icon" }, "\u2699"),
            "C\u00E1ch hi\u1EC3n th\u1ECB"),
        React.createElement("fieldset", null,
            React.createElement("legend", { className: "sr-only" }, "S\u1ED1 l\u1EDBp hi\u1EC3n th\u1ECB"),
            options.map(([key, title, hint]) => React.createElement("label", { className: "option", key: key },
                React.createElement("input", { type: "radio", name: "view", value: key, checked: key === view, onChange: () => onView(key) }),
                React.createElement("span", null,
                    React.createElement("strong", null, title),
                    React.createElement("small", null, hint))))),
        React.createElement("div", { className: "model-picker" },
            React.createElement("label", { htmlFor: "method" }, "Ph\u01B0\u01A1ng ph\u00E1p nh\u1EADn di\u1EC7n"),
            React.createElement("select", { id: "method", value: method, onChange: e => onMethod(e.target.value) },
                methods.map(m => React.createElement("option", { key: m.key, value: m.key }, m.name)),
                React.createElement("option", { value: "all" }, "So s\u00E1nh c\u1EA3 ba m\u00F4 h\u00ECnh")),
            missing.length > 0 && React.createElement("p", { className: "checkpoint-note" },
                "Thi\u1EBFu tr\u1ECDng s\u1ED1 trong ",
                React.createElement("code", null, "checkpoints/"),
                " \u00B7 ",
                missing.map(m => m.checkpoint).join(", "))));
}
