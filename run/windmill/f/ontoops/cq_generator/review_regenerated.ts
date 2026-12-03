import * as wmill from "windmill-client";

export async function main(document_id: string): Promise<{
    resume: string;
    cancel: string;
    approvalPage: string;
    review_url: string;
    document_id: string;
}> {
    const urls = await wmill.getResumeUrls();
    const base = process.env.WM_BASE_URL ?? "";
    const query = new URLSearchParams({ document_id, gate: "regenerated", resume: urls.resume });
    const review_url = `${base}/apps_raw/get/f/ontoops/cq_review?${query}`;
    console.log(`review_url: ${review_url}`);
    // Windmill renders resume/cancel/approvalPage as buttons; approvalPage points at the review app.
    return { ...urls, approvalPage: review_url, review_url, document_id };
}
