// EntitlementService.swift
//
// Is this account Premium, and may this match have its reel?
//
// Online, the server answers: getEntitlement for the account screen and the
// home line, claimMatch at the moment a reel is made (Premium passes; a free
// member spends the one free match per rolling 60 days).
//
// Offline, a Premium member still gets their reel, under the grace rules of
// desktop/entitlement.py, ported here (Grace.evaluate):
//
//   * the window starts at the `iat` of the last Firebase ID token -- stamped
//     by Google and carried in the JWT, so the app can't move it -- and lasts
//     14 days;
//   * `entExp`, the entitlement's own expiry in the claim, still bounds it:
//     grace extends a missed check, never a lapsed subscription;
//   * the highest clock ever seen (hwm) fails a clock set back, and a count
//     of offline reels bounds it in use as well as time.
//
// A free member offline is not let through: the free match is counted on the
// server, so their match waits with "Connect to the internet to make this
// reel". None of this is DRM; see desktop/entitlement.py.
import Foundation
import Security

/// The claims the app reads from a Firebase ID token. Not verified: the
/// token came from Google over TLS and is kept in the keychain.
struct TokenClaims: Equatable {
    var uid: String
    var iat: Date?
    var entitled: Bool
    var entExp: Date?
    var plan: String?

    init(uid: String, iat: Date?, entitled: Bool, entExp: Date?, plan: String?) {
        self.uid = uid; self.iat = iat; self.entitled = entitled; self.entExp = entExp; self.plan = plan
    }

    init?(jwt: String) {
        let parts = jwt.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 3, let data = Self.base64URLDecode(String(parts[1])),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        func date(_ key: String) -> Date? { (json[key] as? NSNumber).map { Date(timeIntervalSince1970: $0.doubleValue) } }
        uid = json["user_id"] as? String ?? json["sub"] as? String ?? ""
        iat = date("iat")
        let ent = json["ent"]
        entitled = (ent as? NSNumber)?.boolValue ?? (ent as? Bool) ?? false
        entExp = date("entExp")
        plan = json["pl"] as? String
    }

    static func base64URLDecode(_ text: String) -> Data? {
        var base64 = text.replacingOccurrences(of: "-", with: "+").replacingOccurrences(of: "_", with: "/")
        base64 += String(repeating: "=", count: (4 - base64.count % 4) % 4)
        return Data(base64Encoded: base64)
    }

    static func base64URL(_ data: Data) -> String {
        data.base64EncodedString().replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_").replacingOccurrences(of: "=", with: "")
    }
}

/// desktop/entitlement.py's evaluate(), for the reel gate. Pure.
enum Grace {
    static let days = 14
    static let seconds = TimeInterval(days * 86400)
    static let clockSkewTolerance: TimeInterval = 300
    static let maxOfflineUses = 30

    enum State: Equatable {
        case unentitled(String)          // no Premium claim
        case entitled                    // verified online, currently Premium
        case grace(daysLeft: Int)        // offline, still inside grace
        case expired(String)             // lapsed, or grace ran out

        var allowsReel: Bool {
            switch self { case .entitled, .grace: true; default: false }
        }
    }

    static func evaluate(claims: TokenClaims?, now: Date, online: Bool,
                         highWaterMark: Date, offlineUses: Int) -> State {
        guard let claims else { return .unentitled("no usable token") }
        guard claims.entitled, let entExp = claims.entExp else { return .unentitled("no entitlement claim") }
        // A subscription that has run out is expired online or not; entExp
        // already carries the issuer's slack.
        if now >= entExp { return .expired("subscription lapsed") }
        if online { return .entitled }
        guard let iat = claims.iat else { return .expired("token has no iat") }
        if now < highWaterMark.addingTimeInterval(-clockSkewTolerance) { return .expired("clock rolled back") }
        if offlineUses >= maxOfflineUses { return .expired("too many offline reels") }
        if now >= iat.addingTimeInterval(seconds) { return .expired("grace window elapsed") }
        // Unreachable while the entExp check above stands; kept as the
        // invariant that grace never extends a lapsed subscription.
        if now >= entExp.addingTimeInterval(seconds) { return .expired("past entitlement grace") }
        let left = Int(iat.addingTimeInterval(seconds).timeIntervalSince(now) / 86400)
        return .grace(daysLeft: left)
    }
}

/// The last ID token (keychain, this device only) and the offline counters.
enum TokenCache {
    private static let service = "com.build2launch.anyatennis.idtoken"
    private static let hwmKey = "AnyaEntitlementHWM"
    private static let offlineKey = "AnyaEntitlementOfflineUses"

    static func save(_ token: String, uid: String) {
        delete()
        let query: [String: Any] = [kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service,
                                    kSecAttrAccount as String: uid, kSecValueData as String: Data(token.utf8),
                                    kSecAttrAccessible as String: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly]
        SecItemAdd(query as CFDictionary, nil)
    }

    static func load(uid: String) -> String? {
        let query: [String: Any] = [kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service,
                                    kSecAttrAccount as String: uid, kSecReturnData as String: true]
        var item: CFTypeRef?
        guard SecItemCopyMatching(query as CFDictionary, &item) == errSecSuccess, let data = item as? Data else { return nil }
        return String(data: data, encoding: .utf8)
    }

    static func delete() {
        SecItemDelete([kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service] as CFDictionary)
        offlineUses = 0
    }

    static var highWaterMark: Date {
        get { Date(timeIntervalSince1970: UserDefaults.standard.double(forKey: hwmKey)) }
        set { UserDefaults.standard.set(max(newValue, highWaterMark).timeIntervalSince1970, forKey: hwmKey) }
    }

    static var offlineUses: Int {
        get { UserDefaults.standard.integer(forKey: offlineKey) }
        set { UserDefaults.standard.set(newValue, forKey: offlineKey) }
    }
}

@MainActor
final class EntitlementService: ObservableObject {
    /// The last getEntitlement answer for the signed-in account.
    @Published private(set) var info: EntitlementInfo?
    /// The last refresh couldn't reach the server.
    @Published private(set) var offline = false

    let backend: AccountBackend
    private let auth: AuthService

    init(backend: AccountBackend, auth: AuthService) {
        self.backend = backend
        self.auth = auth
    }

    /// Premium by the server's last word, or by the cached claim offline.
    var isPremium: Bool {
        if let info { return info.isPremium }
        return offlineGrace.allowsReel
    }

    /// The claim in the cached token, under the offline grace rules (without counting a use).
    var offlineGrace: Grace.State {
        guard let uid = auth.user?.uid else { return .unentitled("signed out") }
        return Grace.evaluate(claims: TokenCache.load(uid: uid).flatMap(TokenClaims.init(jwt:)), now: Date(),
                              online: false, highWaterMark: TokenCache.highWaterMark,
                              offlineUses: TokenCache.offlineUses)
    }

    /// Ask the server again (launch, sign-in, after a purchase), and pick up
    /// the claim in a fresh token.
    func refresh() async {
        guard let user = auth.user else {
            info = nil
            offline = false
            return
        }
        do {
            let fresh = try await backend.getEntitlement()
            guard auth.user?.uid == user.uid else { return }
            info = fresh
            offline = false
            await refreshToken()
        } catch {
            offline = AccountError.isOffline(error)
            #if DEBUG
            print("[account] getEntitlement failed: \(error)")
            #endif
        }
    }

    /// After any grant: a new ID token so the claim is current (and cached
    /// for offline grace).
    func refreshToken() async {
        guard let uid = auth.user?.uid, let token = try? await auth.idToken(forceRefresh: true) else { return }
        TokenCache.save(token, uid: uid)
        TokenCache.highWaterMark = Date()
    }

    func signedOut() {
        info = nil
        offline = false
        TokenCache.delete()
    }

    // ── the reel gate ─────────────────────────────────────────────────────

    enum ReelGate: Equatable {
        case allowed
        case signIn
        case premium(nextFreeAt: Date?)
        case offline
        case failed(String)
    }

    /// May the match `matchID` have its reel made now? Spends the free match
    /// if that's what lets it through (idempotent per match on the server).
    func authorizeReel(matchID: String) async -> ReelGate {
        guard let uid = auth.user?.uid else { return .signIn }
        do {
            let result = try await backend.claimMatch(matchID: matchID)
            Task { await refresh() }          // the home line: "Next free match …"
            if case .refused(let next) = result { return .premium(nextFreeAt: next) }
            return .allowed
        } catch where AccountError.isOffline(error) {
            let now = Date()
            let state = Grace.evaluate(claims: TokenCache.load(uid: uid).flatMap(TokenClaims.init(jwt:)), now: now,
                                       online: false, highWaterMark: TokenCache.highWaterMark,
                                       offlineUses: TokenCache.offlineUses)
            TokenCache.highWaterMark = now
            guard state.allowsReel else { return .offline }
            TokenCache.offlineUses += 1
            return .allowed
        } catch AccountError.signInRequired {
            return .signIn
        } catch {
            return .failed(error.localizedDescription)
        }
    }

    // ── for the screens ───────────────────────────────────────────────────

    /// One line for the home screen.
    var statusLine: String {
        guard auth.user != nil else { return "Sign in to make reels · 1 free match every \(AccountConfig.freeMatchDays) days" }
        if isPremium { return "Premium" + (info?.source.map { " · billed through \($0.billedThrough)" } ?? "") }
        guard let info else { return offline ? "Offline · free matches need the internet" : "" }
        if info.freeMatchAvailable { return "1 free match available" }
        if let next = info.nextFreeAt { return "Next free match \(next.formatted(.dateTime.month(.abbreviated).day()))" }
        return "Free plan"
    }

    /// No free match left and not Premium (for the start-of-match banner).
    var noFreeMatchLeft: Bool {
        guard let info, !isPremium else { return false }
        return !info.freeMatchAvailable
    }
}
