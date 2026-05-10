const API_URL = "http://localhost:8000";

const Api = {
    async extract(file) {
        const formData = new FormData();
        formData.append("file", file);
        const response = await fetch(`${API_URL}/extract`, {
            method: "POST",
            body: formData
        });
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || "Extraction failed");
        }
        return await response.json();
    },

    async perturb(embedding, epsilon, useInversionResistance = false) {
        const response = await fetch(`${API_URL}/perturb`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ 
                embedding, 
                epsilon,
                use_inversion_resistance: useInversionResistance
            })
        });
        if (!response.ok) throw new Error("Perturbation failed");
        return await response.json();
    },

    async federated(embedding, epsilon) {
        const response = await fetch(`${API_URL}/federated`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ embedding, epsilon })
        });
        if (!response.ok) throw new Error("Federation simulation failed");
        return await response.json();
    },

    async securityAudit(embedding, isProtected, clientData = null) {
        const response = await fetch(`${API_URL}/security_audit`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ 
                embedding, 
                is_protected: isProtected,
                client_data: clientData
            })
        });
        if (!response.ok) throw new Error("Security audit failed");
        return await response.json();
    },

    async evaluate(embedding) {
        const response = await fetch(`${API_URL}/evaluate`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ embedding })
        });
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || "Evaluation failed");
        }
        return await response.json();
    },

    async export(format) {
        const response = await fetch(`${API_URL}/export/${format}`);
        if (!response.ok) throw new Error("Export failed");
        return await response.json();
    },
    
    async getSamples(num = 1) {
        const response = await fetch(`${API_URL}/dataset/samples?num=${num}`);
        if (!response.ok) throw new Error("Failed to fetch samples");
        return await response.json();
    }
};
