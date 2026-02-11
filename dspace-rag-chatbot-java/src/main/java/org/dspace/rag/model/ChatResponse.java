package org.dspace.rag.model;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;
import java.util.Map;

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

    public static class PaginationInfo {
        
        @JsonProperty("page")
        private Integer page;
        
        @JsonProperty("page_size")
        private Integer pageSize;
        
        @JsonProperty("total_results")
        private Integer totalResults;
        
        @JsonProperty("has_more")
        private Boolean hasMore;
        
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
    }

    public static class DocumentResult {
        
        @JsonProperty("content")
        private String content;
        
        @JsonProperty("title")
        private String title;
        
        @JsonProperty("description")
        private String description;
        
        @JsonProperty("fulltext_preview")
        private String fulltextPreview;
        
        @JsonProperty("metadata")
        private Map<String, Object> metadata;
        
        @JsonProperty("distance")
        private Double distance;
        
        @JsonProperty("similarity_score")
        private Double similarityScore;
        
        @JsonProperty("solr_id")
        private String solrId;
        
        @JsonProperty("num_chunks")
        private Integer numChunks;
        
        @JsonProperty("total_chunks_expected")
        private Integer totalChunksExpected;
        
        @JsonProperty("rank")
        private Integer rank;
        
        public DocumentResult() {
        }
        
        public String getContent() {
            return content;
        }
        
        public void setContent(String content) {
            this.content = content;
        }
        
        public String getTitle() {
            return title;
        }
        
        public void setTitle(String title) {
            this.title = title;
        }
        
        public String getDescription() {
            return description;
        }
        
        public void setDescription(String description) {
            this.description = description;
        }
        
        public String getFulltextPreview() {
            return fulltextPreview;
        }
        
        public void setFulltextPreview(String fulltextPreview) {
            this.fulltextPreview = fulltextPreview;
        }
        
        public Map<String, Object> getMetadata() {
            return metadata;
        }
        
        public void setMetadata(Map<String, Object> metadata) {
            this.metadata = metadata;
        }
        
        public Double getDistance() {
            return distance;
        }
        
        public void setDistance(Double distance) {
            this.distance = distance;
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
        
        public Integer getRank() {
            return rank;
        }
        
        public void setRank(Integer rank) {
            this.rank = rank;
        }
    }
}

