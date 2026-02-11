package org.dspace.rag.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.dspace.rag.model.ChatRequest;
import org.dspace.rag.model.ChatResponse;
import java.util.List;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;

@Service
public class RagChatbotService {
    
    private static final Logger log = LoggerFactory.getLogger(RagChatbotService.class);
    
    //IMPORTANT! add to local.cfg when setting up, it's not in the example file
    @Value("${rag.chatbot.url:http://localhost:5001}")
    private String ragChatbotUrl;
    
    //IMPORTANT! add to local.cfg when setting up, it's not in the example file
    @Value("${rag.chatbot.timeout:30}")
    private int timeoutSeconds;
    
    private final HttpClient httpClient;
    private final ObjectMapper objectMapper;
    
    public RagChatbotService() {
        this.httpClient = HttpClient.newBuilder()
            .connectTimeout(Duration.ofSeconds(10))
            .build();
        this.objectMapper = new ObjectMapper();
    }
    
    public ChatResponse chat(String query) throws Exception {
        return chat(query, null, null);
    }
    
    public ChatResponse chat(String query, Integer page, Integer pageSize) throws Exception {
        if (query == null || query.trim().isEmpty()) {
            throw new IllegalArgumentException("Query cannot be empty");
        }
        
        ChatRequest request = new ChatRequest(query, page, pageSize);
        String requestBody = objectMapper.writeValueAsString(request);
        
        HttpRequest httpRequest = HttpRequest.newBuilder()
            .uri(URI.create(ragChatbotUrl + "/api/chat"))
            .header("Content-Type", "application/json")
            .timeout(Duration.ofSeconds(timeoutSeconds))
            .POST(HttpRequest.BodyPublishers.ofString(requestBody))
            .build();
        
        log.debug("Sending chat request to RAG chatbot: query={}, page={}, pageSize={}", 
            query, page, pageSize);
        
        HttpResponse<String> response = httpClient.send(
            httpRequest, 
            HttpResponse.BodyHandlers.ofString()
        );
        
        if (response.statusCode() != 200) {
            log.error("RAG chatbot returned error status: {}", response.statusCode());
            throw new RuntimeException("RAG chatbot error: " + response.statusCode());
        }
        
        ChatResponse chatResponse = objectMapper.readValue(
            response.body(), 
            ChatResponse.class
        );
        
        log.debug("Received chat response from RAG chatbot (documents: {}, hasMore: {})", 
            chatResponse.getNumDocsFound(),
            chatResponse.getPagination() != null ? chatResponse.getPagination().getHasMore() : null);
        
        return chatResponse;
    }
    
    public boolean isHealthy() {
        try {
            HttpRequest httpRequest = HttpRequest.newBuilder()
                .uri(URI.create(ragChatbotUrl + "/api/health"))
                .timeout(Duration.ofSeconds(5))
                .GET()
                .build();
            
            HttpResponse<String> response = httpClient.send(
                httpRequest, 
                HttpResponse.BodyHandlers.ofString()
            );
            
            return response.statusCode() == 200;
        } catch (Exception e) {
            log.error("RAG chatbot health check failed", e);
            return false;
        }
    }
}

