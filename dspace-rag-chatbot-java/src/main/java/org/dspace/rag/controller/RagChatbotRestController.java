package org.dspace.rag.controller;

import org.dspace.rag.model.ChatRequest;
import org.dspace.rag.model.ChatResponse;
import org.dspace.rag.model.HealthStatus;
import org.dspace.rag.model.RagErrorResponse;
import org.dspace.rag.service.RagChatbotException;
import org.dspace.rag.service.RagChatbotService;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.util.HashMap;
import java.util.Map;

@RestController
@RequestMapping("/api/rag")
public class RagChatbotRestController {

    private static final Logger log = LoggerFactory.getLogger(RagChatbotRestController.class);

    @Autowired
    private RagChatbotService ragChatbotService;

    /**
     * Chat endpoint - multi-turn
     *
     * POST /api/rag/chat
     */
    @PostMapping("/chat")
    public ResponseEntity<?> chat(@RequestBody ChatRequest request) {
        try {
            log.info(
                "Received chat request: hasMessages={}, page={}, pageSize={}",
                request != null && request.getMessages() != null,
                request != null ? request.getPage() : null,
                request != null ? request.getPageSize() : null
            );

            ChatResponse response = ragChatbotService.chat(request);
            return ResponseEntity.ok(response);

        } catch (IllegalArgumentException e) {
            log.warn("Invalid chat request: {}", e.getMessage());
            return ResponseEntity.badRequest().body(validationError(e.getMessage()));

        } catch (RagChatbotException e) {
            log.warn("RAG chatbot upstream error: {}", e.getMessage());
            RagErrorResponse body = e.getErrorBody();
            if (body == null) {
                body = new RagErrorResponse();
                body.setSuccess(false);
                body.setError(e.getMessage());
                body.setErrorCode("upstream_error");
            }
            HttpStatus status = HttpStatus.resolve(e.getStatusCode());
            if (status == null) {
                status = HttpStatus.BAD_GATEWAY;
            }
            return ResponseEntity.status(status).body(body);

        } catch (Exception e) {
            log.error("Error processing chat request", e);
            RagErrorResponse error = new RagErrorResponse();
            error.setSuccess(false);
            error.setError("Internal server error: " + e.getMessage());
            error.setErrorCode("internal_error");
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR).body(error);
        }
    }

    @GetMapping("/health")
    public ResponseEntity<?> health() {
        try {
            HealthStatus upstream = ragChatbotService.getHealth();

            Map<String, Object> status = new HashMap<>();
            if (upstream != null && upstream.getStatus() != null) {
                status.put("status", upstream.getStatus());
                status.put(
                    "service",
                    upstream.getService() != null ? upstream.getService() : "RAG Chatbot"
                );
            } else {
                status.put("status", "unhealthy");
                status.put("service", "RAG Chatbot");
            }

            boolean ok = ragChatbotService.isHealthy();
            HttpStatus httpStatus = ok ? HttpStatus.OK : HttpStatus.SERVICE_UNAVAILABLE;

            return ResponseEntity.status(httpStatus).body(status);

        } catch (Exception e) {
            log.error("Error checking health", e);
            Map<String, String> error = new HashMap<>();
            error.put("status", "error");
            error.put("error", e.getMessage());
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR).body(error);
        }
    }

    private static Map<String, Object> validationError(String message) {
        Map<String, Object> error = new HashMap<>();
        error.put("success", false);
        error.put("error", message);
        error.put("error_code", "validation_error");
        return error;
    }
}
