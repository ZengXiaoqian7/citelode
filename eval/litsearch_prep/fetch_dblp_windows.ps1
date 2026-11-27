param(
    [Parameter(Mandatory=$true)][string]$Uri,
    [Parameter(Mandatory=$true)][string]$OutputPath,
    [int]$TimeoutSec = 45
)
$ErrorActionPreference = 'Stop'
$endpoint = [Uri]$Uri
if ($endpoint.Scheme -ne 'https' -or $endpoint.Host -ne 'sparql.dblp.org' -or
    $endpoint.AbsolutePath -ne '/sparql' -or $endpoint.UserInfo -ne '' -or $endpoint.Port -ne 443) {
    throw 'Only the official DBLP SPARQL HTTPS endpoint is allowed'
}
try {
    $reply = Invoke-WebRequest -Uri $Uri -MaximumRedirection 0 -TimeoutSec $TimeoutSec -Headers @{
        'Accept'='application/sparql-results+json'
        'User-Agent'='CiteLode-course-project/0.1'
    }
    $status = [int]$reply.StatusCode
    $body = $reply.RawContentStream.ToArray()
    $retryAfter = $reply.Headers['Retry-After'] -join ''
} catch {
    $httpReply = $_.Exception.Response
    if ($null -eq $httpReply) {
        @{transport_error=$_.Exception.GetType().Name} | ConvertTo-Json -Compress
        exit 1
    }
    $status = [int]$httpReply.StatusCode
    $body = $httpReply.Content.ReadAsByteArrayAsync().GetAwaiter().GetResult()
    $retryAfter = if ($httpReply.Headers.RetryAfter) { $httpReply.Headers.RetryAfter.ToString() } else { '' }
}
if ($body.Length -gt 16MB) { throw 'DBLP response exceeds 16 MiB' }
[IO.File]::WriteAllBytes($OutputPath, $body)
@{status=$status;retry_after=$retryAfter} | ConvertTo-Json -Compress
