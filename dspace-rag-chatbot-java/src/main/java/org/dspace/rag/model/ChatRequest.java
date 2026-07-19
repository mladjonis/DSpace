package org.dspace.rag.model;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;

public class ChatRequest {

    @JsonProperty("messages")
    private List<ChatMessage> messages;

    @JsonProperty("page")
    private Integer page;

    @JsonProperty("page_size")
    private Integer pageSize;

    public ChatRequest() {
    }

    public ChatRequest(List<ChatMessage> messages, Integer page, Integer pageSize) {
        this.messages = messages;
        this.page = page;
        this.pageSize = pageSize;
    }

    public List<ChatMessage> getMessages() {
        return messages;
    }

    public void setMessages(List<ChatMessage> messages) {
        this.messages = messages;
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
