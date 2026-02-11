package org.dspace.rag.controller;

import org.dspace.rag.model.ChatRequest;
import org.dspace.rag.model.ChatResponse;
import org.dspace.rag.service.RagChatbotService;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.web.bind.annotation.*;

import java.util.HashMap;
import java.util.Map;

@RestController
@RequestMapping("/api/rag")
public class RagChatbotRestController {
    
    private static final Logger log = LoggerFactory.getLogger(RagChatbotRestController.class);
    
    @Autowired
    private RagChatbotService ragChatbotService;
    
    /**
     * Chat endpoint - Ask questions to retrieve documents
     * 
     * POST /api/rag/chat
     * Body: { 
     *   "query": "your question",
     *   "page": 1,        // Optional, default 1
     *   "page_size": 10   // Optional, uses Python service default
     * }
     * 
     * @param request ChatRequest containing the user's query and optional pagination parameters
     * @return ChatResponse with answer and relevant documents, including pagination info
     */
    @PostMapping("/chat")
    public ResponseEntity<?> chat(@RequestBody ChatRequest request) {
        try {
            if (request == null || request.getQuery() == null || request.getQuery().trim().isEmpty()) {
                Map<String, String> error = new HashMap<>();
                error.put("error", "Query cannot be empty");
                return ResponseEntity.badRequest().body(error);
            }

            if (request.getPage() != null && request.getPage() < 1) {
                Map<String, String> error = new HashMap<>();
                error.put("error", "Page must be a positive integer");
                return ResponseEntity.badRequest().body(error);
            }
            
            if (request.getPageSize() != null && request.getPageSize() < 1) {
                Map<String, String> error = new HashMap<>();
                error.put("error", "Page size must be a positive integer");
                return ResponseEntity.badRequest().body(error);
            }
            
            log.info("Received chat query: query={}, page={}, pageSize={}", 
                request.getQuery(), request.getPage(), request.getPageSize());
            
            ChatResponse response = ragChatbotService.chat(
                request.getQuery(), 
                request.getPage(), 
                request.getPageSize()
            );
            
            return ResponseEntity.ok(response);
            
        } catch (IllegalArgumentException e) {
            log.warn("Invalid chat request: {}", e.getMessage());
            Map<String, String> error = new HashMap<>();
            error.put("error", e.getMessage());
            return ResponseEntity.badRequest().body(error);
            
        } catch (Exception e) {
            log.error("Error processing chat request", e);
            Map<String, String> error = new HashMap<>();
            error.put("error", "Internal server error: " + e.getMessage());
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR).body(error);
        }
    }
    
    @GetMapping("/health")
    public ResponseEntity<?> health() {
        try {
            boolean healthy = ragChatbotService.isHealthy();
            
            Map<String, Object> status = new HashMap<>();
            status.put("status", healthy ? "healthy" : "unhealthy");
            status.put("service", "RAG Chatbot");
            
            HttpStatus httpStatus = healthy ? HttpStatus.OK : HttpStatus.SERVICE_UNAVAILABLE;
            
            return ResponseEntity.status(httpStatus).body(status);
            
        } catch (Exception e) {
            log.error("Error checking health", e);
            Map<String, String> error = new HashMap<>();
            error.put("status", "error");
            error.put("error", e.getMessage());
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR).body(error);
        }
    }
}

