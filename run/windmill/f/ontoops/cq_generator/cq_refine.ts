export async function main(
    base_url: string,
    document_id: string,
): Promise<{
    document_id: string;
    waves: number;
    checks: number;
    accepted: number;
    rejected: number;
    noted: number;
    children: number;
    dropped: number;
}> {
    const response = await fetch(`${base_url}/indexing/cq-refine`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ document_id }),
    });
    if (!response.ok) {
        throw new Error(`POST /indexing/cq-refine failed: HTTP ${response.status} ${await response.text()}`);
    }
    return await response.json();
}
