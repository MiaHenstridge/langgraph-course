# Agent Middleware

## Why middleware?
* Run shared behavior/logic on every request (e.g., logging, authentication, rate limits)
* Injecting the logic directly into the endpoint will create lots of duplicate code - not the best practice
* Best practice: Use middlewares. Every request passes through the middleware before reaching the application
* The middleware can inspect the request, modify it, reject it, allow it to continue
* Responses from applications can also be passed through a middleware as well

## Example (Pseudocode)

```pseudocode
def middleware(request):
    check_auth(request.user)        # may reject → return 401
    rate_limiter.check(request.user_id)
    log_request(request)
    response = endpoint(request)    # the actual app
    log_response(response)          # middleware can act on the way out too
    return response
```

## Agent middleware
* Agent middleware needs more than one checkpoint
* Before agent, after agent
* Before model, after model
* Before tool call, after tool call
![agent-middleware](agent-middleware.png)


## Middleware use cases: Security and reliability
* Harness engineering - mostly engineering middleware
* **Context engineering** (e.g., inject instructions, model selection, tool exposure, message summarization)
* **Reliability** (e.g., retry logic, rate limiting, exponential backoff, model fallback, control tool errors)
* **Cost control** (e.g., model call limit, tool call limit, context limit)
* **Security & guardrails** (e.g., PII protection, tool auth, output guardrails)
