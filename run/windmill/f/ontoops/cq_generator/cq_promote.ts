export async function main(
    base_url: string,
    document_id: string,
): Promise<{ document_id: string; cq_ids: string[] }> {
    const response = await fetch(`${base_url}/indexing/cq-promote`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ document_id }),
    });
    if (!response.ok) {
        throw new Error(`POST /indexing/cq-promote failed: HTTP ${response.status} ${await response.text()}`);
    }
    return await response.json();
}
