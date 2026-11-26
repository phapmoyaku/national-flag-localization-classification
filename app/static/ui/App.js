import { ImageUploader } from "./components/ImageUploader.js";
import { PredictionStrategy } from "./components/PredictionStrategy.js";
import { PredictionResult } from "./components/PredictionResult.js";
import { predictFlag } from "./services/predictionService.js";
function App({ config }) {
    const [file, setFile] = React.useState(null);
    const [method, setMethod] = React.useState(config.selected);
    const [view, setView] = React.useState("top3");
    const [data, setData] = React.useState(null);
    const [error, setError] = React.useState("");
    const [busy, setBusy] = React.useState(false);
    const pending = React.useRef(null);
    const reset = React.useCallback(() => {
        pending.current?.abort();
        pending.current = null;
        setBusy(false);
        setData(null);
        setError("");
    }, []);
    const predict = React.useCallback(async (image) => {
        const controller = new AbortController();
        pending.current?.abort();
        pending.current = controller;
        setBusy(true);
        setError("");
        try {
            const result = await predictFlag(config.endpoint, image, method, controller.signal);
            if (controller.signal.aborted)
                return false;
            setData(result);
            return true;
        }
        catch (err) {
            if (!controller.signal.aborted) {
                setData(null);
                setError(err instanceof Error ? err.message : "Không nhận diện được ảnh.");
            }
            return false;
        }
        finally {
            if (pending.current === controller) {
                pending.current = null;
                setBusy(false);
            }
        }
    }, [config.endpoint, method]);
    return React.createElement(React.Fragment, null,
        React.createElement(ImageUploader, { samples: config.samples, file: file, busy: busy, onImage: next => { reset(); setFile(next); }, onPredict: predict, onReset: reset }),
        React.createElement("div", { className: "column" },
            React.createElement(PredictionStrategy, { methods: config.methods, method: method, view: view, onView: setView, onMethod: next => { reset(); setMethod(next); } }),
            React.createElement(PredictionResult, { ...{ config, data, view, busy, error }, hasImage: Boolean(file) })));
}
const config = JSON.parse(document.getElementById("app-config").textContent);
ReactDOM.render(React.createElement(App, { config: config }), document.getElementById("dashboard"));
