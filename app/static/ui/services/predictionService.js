export async function predictFlag(endpoint, image, method, signal) {
    const body = new FormData();
    body.set("image", image);
    body.set("method", method);
    const response = await fetch(endpoint, { method: "POST", body, signal });
    if (!response.headers.get("content-type")?.includes("application/json")) {
        throw new Error("Máy chủ chưa trả về kết quả. Hãy thử lại.");
    }
    const data = await response.json();
    if (!response.ok) {
        throw new Error(data.error || data.missing?.join("\n") || "Không thể nhận diện ảnh.");
    }
    return data;
}
