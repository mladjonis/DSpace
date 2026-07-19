package org.dspace.rag.model;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;
import java.util.Map;

@JsonIgnoreProperties(ignoreUnknown = true)
public class ChatResponse {

    @JsonProperty("success")
    private boolean success;

    @JsonProperty("response")
    private String response;

    @JsonProperty("documents")
    private List<DocumentResult> documents;

    @JsonProperty("query")
    private String query;

    @JsonProperty("num_docs_found")
    private Integer numDocsFound;

    @JsonProperty("pagination")
    private PaginationInfo pagination;

    @JsonProperty("citations")
    private List<Citation> citations;

    @JsonProperty("no_answer")
    private boolean noAnswer;

    @JsonProperty("error")
    private String error;

    public ChatResponse() {
    }

    public boolean isSuccess() {
        return success;
    }

    public void setSuccess(boolean success) {
        this.success = success;
    }

    public String getResponse() {
        return response;
    }

    public void setResponse(String response) {
        this.response = response;
    }

    public List<DocumentResult> getDocuments() {
        return documents;
    }

    public void setDocuments(List<DocumentResult> documents) {
        this.documents = documents;
    }

    public String getQuery() {
        return query;
    }

    public void setQuery(String query) {
        this.query = query;
    }

    public Integer getNumDocsFound() {
        return numDocsFound;
    }

    public void setNumDocsFound(Integer numDocsFound) {
        this.numDocsFound = numDocsFound;
    }

    public String getError() {
        return error;
    }

    public void setError(String error) {
        this.error = error;
    }

    public PaginationInfo getPagination() {
        return pagination;
    }

    public void setPagination(PaginationInfo pagination) {
        this.pagination = pagination;
    }

    public List<Citation> getCitations() {
        return citations;
    }

    public void setCitations(List<Citation> citations) {
        this.citations = citations;
    }

    public boolean isNoAnswer() {
        return noAnswer;
    }

    public void setNoAnswer(boolean noAnswer) {
        this.noAnswer = noAnswer;
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    public static class PaginationInfo {

        @JsonProperty("page")
        private Integer page;

        @JsonProperty("page_size")
        private Integer pageSize;

        @JsonProperty("total_results")
        private Integer totalResults;

        @JsonProperty("has_more")
        private Boolean hasMore;

        @JsonProperty("total_results_is_approximate")
        private Boolean totalResultsIsApproximate;

        public PaginationInfo() {
        }

        public Integer getPage() {
            return page;
        }

        public void setPage(Integer page) {
            this.page = page;
        }

        public Integer getPageSize() {
            return pageSize;
        }

        public void setPageSize(Integer pageSize) {
            this.pageSize = pageSize;
        }

        public Integer getTotalResults() {
            return totalResults;
        }

        public void setTotalResults(Integer totalResults) {
            this.totalResults = totalResults;
        }

        public Boolean getHasMore() {
            return hasMore;
        }

        public void setHasMore(Boolean hasMore) {
            this.hasMore = hasMore;
        }

        public Boolean getTotalResultsIsApproximate() {
            return totalResultsIsApproximate;
        }

        public void setTotalResultsIsApproximate(Boolean totalResultsIsApproximate) {
            this.totalResultsIsApproximate = totalResultsIsApproximate;
        }
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    public static class DocumentResult {

        @JsonProperty("content")
        private String content;

        @JsonProperty("metadata")
        private Map<String, Object> metadata;

        @JsonProperty("similarity_score")
        private Double similarityScore;

        @JsonProperty("solr_id")
        private String solrId;

        @JsonProperty("num_chunks")
        private Integer numChunks;

        @JsonProperty("total_chunks_expected")
        private Integer totalChunksExpected;

        public DocumentResult() {
        }

        public String getContent() {
            return content;
        }

        public void setContent(String content) {
            this.content = content;
        }

        public Map<String, Object> getMetadata() {
            return metadata;
        }

        public void setMetadata(Map<String, Object> metadata) {
            this.metadata = metadata;
        }

        public Double getSimilarityScore() {
            return similarityScore;
        }

        public void setSimilarityScore(Double similarityScore) {
            this.similarityScore = similarityScore;
        }

        public String getSolrId() {
            return solrId;
        }

        public void setSolrId(String solrId) {
            this.solrId = solrId;
        }

        public Integer getNumChunks() {
            return numChunks;
        }

        public void setNumChunks(Integer numChunks) {
            this.numChunks = numChunks;
        }

        public Integer getTotalChunksExpected() {
            return totalChunksExpected;
        }

        public void setTotalChunksExpected(Integer totalChunksExpected) {
            this.totalChunksExpected = totalChunksExpected;
        }
    }
}
