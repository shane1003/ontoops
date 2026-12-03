export async function main(
    base_url: string,
    path: string,
    document_id: string,
    base_iri?: string,
): Promise<Record<string, unknown>> {
    const body = base_iri === undefined ? { document_id } : { document_id, base_iri };
    const response = await fetch(`${base_url}/${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
    });
    if (!response.ok) {
        throw new Error(`${path}: HTTP ${response.status} ${await response.text()}`);
    }
    return await response.json();
}
