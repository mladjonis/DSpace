package org.dspace.rag.model;

import com.fasterxml.jackson.annotation.JsonProperty;

public class ChatRequest {
    
    @JsonProperty("query")
    private String query;
    
    @JsonProperty("page")
    private Integer page;  // Nullable - defaults to 1 if not provided
    
    @JsonProperty("page_size")
    private Integer pageSize;  // Nullable - uses service default if not provided
    
    public ChatRequest() {
    }
    
    public ChatRequest(String query) {
        this.query = query;
    }
    
    public ChatRequest(String query, Integer page, Integer pageSize) {
        this.query = query;
        this.page = page;
        this.pageSize = pageSize;
    }
    
    public String getQuery() {
        return query;
    }
    
    public void setQuery(String query) {
        this.query = query;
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
}

