const $ = (id) => document.getElementById(id);
const analyzeButton = $("analyzeButton");

analyzeButton.addEventListener("click", async () => {
    const request = {
        facts: $("facts").value.trim(),
        legal_issues: $("issues").value.trim(),
        petitioner_arguments: $("petitioner").value.trim(),
        respondent_arguments: $("respondent").value.trim(),
        evidence: $("evidence").value.trim(),
        statutes: $("statutes").value.trim(),
        question: $("question").value.trim(),
        top_k: Number($("topK").value),
        use_graph: $("useGraph").checked,
    };

    if (!request.facts && !request.legal_issues && !request.question) {
        alert("Please provide at least facts, a legal issue, or a research question.");
        return;
    }

    $("loading").classList.remove("hidden");
    $("results").classList.add("hidden");
    analyzeButton.disabled = true;
    try {
        const response = await fetch("/api/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(request),
        });
        if (!response.ok) throw new Error("The case could not be analyzed.");
        render(await response.json());
        $("results").classList.remove("hidden");
    } catch (error) {
        alert(error.message);
    } finally {
        $("loading").classList.add("hidden");
        analyzeButton.disabled = false;
    }
});

function render(data) {
    $("analysis").innerText = data.analysis;
    $("retrievalMode").innerText = data.retrieval_mode;
    const target = $("precedents");
    target.innerHTML = data.precedents.length ? "" : "<p>No relevant precedent found.</p>";
    data.precedents.forEach((precedent, index) => {
        const card = document.createElement("div");
        card.className = "precedent-card";
        card.innerHTML = `<div class="precedent-number">${index + 1}</div>
            <h4>${escapeHtml(precedent.case_name)}</h4>
            ${precedent.score == null ? "" : `<div class="score">Relevance score: ${precedent.score}</div>`}
            ${precedent.reasons.length ? `<div class="why"><strong>Why relevant</strong><ul>${precedent.reasons.map((r) => `<li>${escapeHtml(r)}</li>`).join("")}</ul></div>` : ""}
            ${precedent.passages.map(renderPassage).join("")}`;
        target.appendChild(card);
    });

    const graph = $("graphCandidates");
    graph.innerHTML = data.graph_candidates.length ?
        `<h3>Citation-Connected Candidates</h3><p class="candidate-warning">Graph connectivity is discovery provenance only. These candidates do not support analysis until passage evidence is retrieved.</p>` +
        data.graph_candidates.map((candidate) => `<div class="candidate-card"><strong>${escapeHtml(candidate.case_name || `Document ${candidate.doc_id}`)}</strong><div>${escapeHtml(candidate.relationship)} · graph distance ${candidate.graph_distance}</div><div class="candidate-warning">Candidate precedent — passage evidence not yet retrieved</div></div>`).join("") : "";
}

function renderPassage(passage) {
    const page = passage.page ? ` · Page ${passage.page}` : "";
    return `<div class="passage"><div class="passage-meta">${escapeHtml(passage.section || "Supporting passage")}${page}</div><div>${escapeHtml(passage.text)}</div></div>`;
}

function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text || "";
    return div.innerHTML;
}
