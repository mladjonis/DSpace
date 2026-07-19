package org.dspace.rag.model;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;

@JsonIgnoreProperties(ignoreUnknown = true)
public class Citation {

    @JsonProperty("document_index")
    private Integer documentIndex;

    @JsonProperty("quote")
    private String quote;

    @JsonProperty("verified")
    private Boolean verified;

    public Citation() {
    }

    public Integer getDocumentIndex() {
        return documentIndex;
    }

    public void setDocumentIndex(Integer documentIndex) {
        this.documentIndex = documentIndex;
    }

    public String getQuote() {
        return quote;
    }

    public void setQuote(String quote) {
        this.quote = quote;
    }

    public Boolean getVerified() {
        return verified;
    }

    public void setVerified(Boolean verified) {
        this.verified = verified;
    }
}
