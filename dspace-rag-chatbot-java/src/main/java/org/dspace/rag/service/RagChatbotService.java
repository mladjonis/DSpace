package org.dspace.rag.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.dspace.rag.model.ChatRequest;
import org.dspace.rag.model.ChatResponse;
import org.dspace.rag.model.HealthStatus;
import org.dspace.rag.model.RagErrorResponse;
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

    @Value("${rag.chatbot.url:http://localhost:5001}")
    private String ragChatbotUrl;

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

    public ChatResponse chat(ChatRequest request) throws Exception {
        ChatRequestValidator.validate(request);

        String requestBody = objectMapper.writeValueAsString(request);

        HttpRequest httpRequest = HttpRequest.newBuilder()
            .uri(URI.create(ragChatbotUrl + "/api/chat"))
            .header("Content-Type", "application/json")
            .timeout(Duration.ofSeconds(timeoutSeconds))
            .POST(HttpRequest.BodyPublishers.ofString(requestBody))
            .build();

        log.debug("Sending chat request to RAG chatbot");

        HttpResponse<String> response = httpClient.send(
            httpRequest,
            HttpResponse.BodyHandlers.ofString()
        );

        if (response.statusCode() != 200) {
            log.error("RAG chatbot returned error status: {}", response.statusCode());
            throw toUpstreamException(response.statusCode(), response.body());
        }

        ChatResponse chatResponse = objectMapper.readValue(
            response.body(),
            ChatResponse.class
        );

        log.debug(
            "Received chat response from RAG chatbot (documents: {}, hasMore: {}, noAnswer: {})",
            chatResponse.getNumDocsFound(),
            chatResponse.getPagination() != null ? chatResponse.getPagination().getHasMore() : null,
            chatResponse.isNoAnswer()
        );

        return chatResponse;
    }

    public HealthStatus getHealth() throws Exception {
        HttpRequest httpRequest = HttpRequest.newBuilder()
            .uri(URI.create(ragChatbotUrl + "/api/health"))
            .timeout(Duration.ofSeconds(5))
            .GET()
            .build();

        HttpResponse<String> response = httpClient.send(
            httpRequest,
            HttpResponse.BodyHandlers.ofString()
        );

        if (response.statusCode() != 200) {
            return null;
        }

        return objectMapper.readValue(response.body(), HealthStatus.class);
    }

    public boolean isHealthy() {
        try {
            HealthStatus status = getHealth();
            if (status == null || status.getStatus() == null) {
                return false;
            }
            String value = status.getStatus();
            return "healthy".equals(value) || "degraded".equals(value);
        } catch (Exception e) {
            log.error("RAG chatbot health check failed", e);
            return false;
        }
    }

    private RagChatbotException toUpstreamException(int statusCode, String body) {
        try {
            RagErrorResponse errorBody = objectMapper.readValue(body, RagErrorResponse.class);
            return new RagChatbotException(statusCode, errorBody);
        } catch (Exception e) {
            RagErrorResponse fallback = new RagErrorResponse();
            fallback.setSuccess(false);
            fallback.setError(body != null && !body.isBlank() ? body : "RAG chatbot error: " + statusCode);
            fallback.setErrorCode("upstream_error");
            return new RagChatbotException(statusCode, fallback);
        }
    }
}
