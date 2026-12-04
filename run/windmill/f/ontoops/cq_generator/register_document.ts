import * as wmill from "windmill-client";

export async function main(
    base_url: string,
    document_file: wmill.S3Object,
    name: string,
): Promise<{ document_id: string; name: string; sha256: string }> {
    const bytes = await wmill.loadS3File(document_file);
    if (bytes === undefined) {
        throw new Error(`S3 object ${document_file.s3} is missing or empty`);
    }
    const form = new FormData();
    form.append("file", new Blob([bytes], { type: "application/pdf" }), name);
    form.append("name", name);
    const response = await fetch(`${base_url}/indexing/documents`, { method: "POST", body: form });
    if (!response.ok) {
        throw new Error(`POST /indexing/documents failed: HTTP ${response.status} ${await response.text()}`);
    }
    return await response.json();
}
