import {ImageUploader} from "./components/ImageUploader.js";
import {PredictionStrategy} from "./components/PredictionStrategy.js";
import {PredictionResult} from "./components/PredictionResult.js";
import {predictFlag} from "./services/predictionService.js";
import type {Config, PredictionResponse, View} from "./types.js";

function App({config}: {config: Config}) {
  const [file, setFile] = React.useState<File | null>(null);
  const [method, setMethod] = React.useState(config.selected);
  const [view, setView] = React.useState<View>("top3");
  const [data, setData] = React.useState<PredictionResponse | null>(null);
  const [error, setError] = React.useState("");
  const [busy, setBusy] = React.useState(false);
  const pending = React.useRef<AbortController | null>(null);

  const reset = React.useCallback(() => {
    pending.current?.abort();
    pending.current = null;
    setBusy(false);
    setData(null);
    setError("");
  }, []);

  const predict = React.useCallback(async (image: File) => {
    const controller = new AbortController();
    pending.current?.abort();
    pending.current = controller;
    setBusy(true);
    setError("");
    try {
      const result = await predictFlag(config.endpoint, image, method, controller.signal);
      if (controller.signal.aborted) return false;
      setData(result);
      return true;
    } catch (err) {
      if (!controller.signal.aborted) {
        setData(null);
        setError(err instanceof Error ? err.message : "Không nhận diện được ảnh.");
      }
      return false;
    } finally {
      if (pending.current === controller) { pending.current = null; setBusy(false); }
    }
  }, [config.endpoint, method]);

  return <>
    <ImageUploader samples={config.samples} file={file} busy={busy} onImage={next => {reset(); setFile(next);}} onPredict={predict} onReset={reset}/>
    <div className="column">
      <PredictionStrategy methods={config.methods} method={method} view={view} onView={setView} onMethod={next => {reset(); setMethod(next);}}/>
      <PredictionResult {...{config, data, view, busy, error}} hasImage={Boolean(file)}/>
    </div>
  </>;
}

const config: Config = JSON.parse(document.getElementById("app-config")!.textContent!);
ReactDOM.render(<App config={config}/>, document.getElementById("dashboard"));
