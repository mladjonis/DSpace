package org.dspace.rag.service;

import org.dspace.rag.model.ChatMessage;
import org.dspace.rag.model.ChatRequest;

public final class ChatRequestValidator {

    private ChatRequestValidator() {
    }

    public static void validate(ChatRequest request) {
        if (request == null) {
            throw new IllegalArgumentException("Request body is required");
        }

        if (request.getMessages() == null || request.getMessages().isEmpty()) {
            throw new IllegalArgumentException("messages must be provided");
        }

        boolean hasUserTurn = false;
        for (ChatMessage message : request.getMessages()) {
            if (message == null) {
                continue;
            }
            String role = message.getRole();
            String content = message.getContent();
            if ("user".equals(role) && content != null && !content.trim().isEmpty()) {
                hasUserTurn = true;
                break;
            }
        }
        if (!hasUserTurn) {
            throw new IllegalArgumentException("messages must contain at least one user turn");
        }

        if (request.getPage() != null && request.getPage() < 1) {
            throw new IllegalArgumentException("Page must be a positive integer");
        }

        if (request.getPageSize() != null && request.getPageSize() < 1) {
            throw new IllegalArgumentException("Page size must be a positive integer");
        }
    }
}
