// StubBackend.swift  (Debug builds only)
//
// The Cloud Functions' rules, played locally, so sign-in, the paywall, a
// StoreKit purchase against Products.storekit, the free-match quota and
// account deletion can all be tried in the simulator before the backend is
// deployed or without GoogleService-Info.plist. Used when the plist is
// missing, or with the launch argument -AnyaStubAccount YES.
//
// It mirrors functions/src (quota.ts, apple.ts): one free match per rolling
// 60 days, idempotent per match id; Premium until the Apple transaction's
// expiresDate; a transaction whose appAccountToken is another account's is
// refused as "already-exists". The JWS is decoded, not verified -- the real
// server verifies the chain. Accounts are kept in UserDefaults.
#if DEBUG
import Foundation

final class StubBackend: AccountBackend {
    static let shared = StubBackend()

    private struct Account: Codable {
        var user: AccountUser
        var appAccountToken = UUID()
        var appleUntil: Date?
        var applePlan: String?
        var appleOriginalID: String?
        var trialUsed = false
        var freeLastAt: Date?
        var freeMatchID: String?
    }

    private struct State: Codable {
        var accounts: [String: Account] = [:]     // by uid
        var signedIn: String?
    }

    private let key = "AnyaStubAccountState"
    /// Clock for tests.
    var now: () -> Date = Date.init

    private var state: State {
        get { UserDefaults.standard.data(forKey: key).flatMap { try? JSONDecoder().decode(State.self, from: $0) } ?? State() }
        set { UserDefaults.standard.set(try? JSONEncoder().encode(newValue), forKey: key) }
    }

    var currentUser: AccountUser? { state.signedIn.flatMap { state.accounts[$0]?.user } }

    // ── auth ──────────────────────────────────────────────────────────────

    func signIn(email: String, provider: String, name: String? = nil) -> AccountUser {
        var state = self.state
        let uid = state.accounts.values.first { $0.user.email.lowercased() == email.lowercased() }?.user.uid
            ?? "stub-" + UUID().uuidString.prefix(8)
        var account = state.accounts[uid] ?? Account(user: AccountUser(uid: uid, email: email, providers: []))
        if !account.user.providers.contains(provider) { account.user.providers.append(provider) }
        if let name { account.user.name = name }
        state.accounts[uid] = account
        state.signedIn = uid
        self.state = state
        return account.user
    }

    func addProvider(_ provider: String) -> AccountUser? {
        mutate { account in
            if !account.user.providers.contains(provider) { account.user.providers.append(provider) }
        }
        return currentUser
    }

    func signOut() {
        var state = self.state
        state.signedIn = nil
        self.state = state
    }

    /// An unsigned JWT with the claim the real server mints: {ent, entExp, pl}.
    func idToken() -> String {
        let account = state.signedIn.flatMap { state.accounts[$0] }
        var claims: [String: Any] = ["iat": Int(now().timeIntervalSince1970), "user_id": account?.user.uid ?? "",
                                     "sub": account?.user.uid ?? ""]
        if let until = account?.appleUntil, until > now() {
            claims["ent"] = 1
            claims["entExp"] = Int(until.timeIntervalSince1970) + 3 * 86400
            claims["pl"] = account?.applePlan
        }
        func encode(_ object: Any) -> String {
            (try? JSONSerialization.data(withJSONObject: object)).map(TokenClaims.base64URL) ?? ""
        }
        return encode(["alg": "none", "typ": "JWT"]) + "." + encode(claims) + ".stub"
    }

    // ── functions ─────────────────────────────────────────────────────────

    func getEntitlement() async throws -> EntitlementInfo {
        guard let account = try signedIn() else { throw AccountError.signInRequired }
        var info = EntitlementInfo()
        let active = (account.appleUntil ?? .distantPast) > now()
        info.active = active
        info.until = active ? account.appleUntil : nil
        info.source = active ? .apple : nil
        info.plan = active ? account.applePlan : nil
        info.status = active ? "active" : nil
        info.currentPeriodEnd = info.until
        info.email = account.user.email
        info.manageURL = active ? URL(string: "https://apps.apple.com/account/subscriptions") : nil
        info.trialUsed = account.trialUsed
        let next = account.freeLastAt.map { $0.addingTimeInterval(Double(AccountConfig.freeMatchDays) * 86400) }
        info.freeMatchAvailable = next.map { $0 <= now() } ?? true
        info.nextFreeAt = info.freeMatchAvailable ? nil : next
        info.appAccountToken = account.appAccountToken
        return info
    }

    func claimMatch(matchID: String) async throws -> ClaimResult {
        guard let account = try signedIn() else { throw AccountError.signInRequired }
        if (account.appleUntil ?? .distantPast) > now() { return .unlimited }
        if account.freeMatchID == matchID { return .already }
        let window = Double(AccountConfig.freeMatchDays) * 86400
        if let last = account.freeLastAt, now().timeIntervalSince(last) < window {
            return .refused(nextFreeAt: last.addingTimeInterval(window))
        }
        let at = now()
        mutate { $0.freeLastAt = at; $0.freeMatchID = matchID }
        return .free(nextFreeAt: at.addingTimeInterval(window))
    }

    func verifyAppleTransaction(jws: String) async throws {
        guard let account = try signedIn() else { throw AccountError.signInRequired }
        let parts = jws.split(separator: ".")
        guard parts.count == 3, let data = TokenClaims.base64URLDecode(String(parts[1])),
              let payload = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw AccountError.message("invalid-argument: not a JWS")
        }
        let original = (payload["originalTransactionId"] as? String) ?? "\(payload["originalTransactionId"] ?? "")"
        // Ownership: the appAccountToken it was bought with, or who linked it first.
        let owner = state.accounts.values.first { other in
            other.user.uid != account.user.uid && (other.appleOriginalID == original
                || (payload["appAccountToken"] as? String).flatMap(UUID.init(uuidString:)) == other.appAccountToken)
        }
        if let owner {
            let email = owner.user.email
            throw AccountError.belongsToAnotherAccount(maskedEmail: "\(email.prefix(1))…@\(email.split(separator: "@").last ?? "")")
        }
        let expires = (payload["expiresDate"] as? NSNumber).map { Date(timeIntervalSince1970: $0.doubleValue / 1000) }
        let revoked = payload["revocationDate"] != nil
        let product = payload["productId"] as? String ?? ""
        mutate { account in
            account.appleOriginalID = original
            account.appleUntil = revoked ? nil : expires
            account.applePlan = product.hasSuffix("annual") ? "a" : "m"
            if payload["offerType"] as? Int == 1 { account.trialUsed = true }
        }
    }

    func deleteAccount() async throws -> EntitlementInfo.Source? {
        guard let account = try signedIn() else { throw AccountError.signInRequired }
        var state = self.state
        state.accounts[account.user.uid] = nil
        state.signedIn = nil
        self.state = state
        return (account.appleUntil ?? .distantPast) > now() ? .apple : nil
    }

    /// Forget every stub account (tests).
    func reset() { UserDefaults.standard.removeObject(forKey: key) }

    // ── internals ─────────────────────────────────────────────────────────

    private func signedIn() throws -> Account? {
        if UserDefaults.standard.bool(forKey: "AnyaStubOffline") { throw AccountError.offline }
        return state.signedIn.flatMap { state.accounts[$0] }
    }

    private func mutate(_ change: (inout Account) -> Void) {
        var state = self.state
        guard let uid = state.signedIn, var account = state.accounts[uid] else { return }
        change(&account)
        state.accounts[uid] = account
        self.state = state
    }
}
#endif
