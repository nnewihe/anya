// AccountBackend.swift
//
// The four Cloud Functions the app calls (Firebase project anya-tennis-61658,
// us-central1; functions/src/), and what they return. All need a signed-in
// user. The server decides entitlement from every payment source (Stripe,
// App Store, Google Play, gifts) and mints it into the ID token's custom
// claim {ent, entExp, pl}; the app never decides it on its own.
//
//   getEntitlement()               plan, billing source, free-match quota
//   claimMatch({matchId, platform}) spend the free match (or pass, if Premium);
//                                   idempotent per matchId
//   verifyAppleTransaction({jws})   hand a StoreKit 2 transaction to the server
//   deleteAccount()                 Apple 5.1.1(v)
//
// FirebaseBackend talks to the real functions. Debug builds without
// GoogleService-Info.plist (or run with -AnyaStubAccount YES) use
// StubBackend instead, so the whole flow, StoreKit purchases included, runs
// in the simulator before the backend is deployed.
import Foundation
#if canImport(FirebaseCore)
import FirebaseCore
import FirebaseFunctions
#endif

enum AccountConfig {
    static let termsURL = URL(string: "https://nnewihe.github.io/anya/terms.html")!
    static let privacyURL = URL(string: "https://nnewihe.github.io/anya/privacy.html#iphone")!
    static let region = "us-central1"
    static let freeMatchDays = 60

    /// GoogleService-Info.plist is in the bundle (tools/firebase_config.sh puts it there).
    static let hasFirebaseConfig = Bundle.main.path(forResource: "GoogleService-Info", ofType: "plist") != nil

    /// Run the account features against StubBackend rather than Firebase.
    static let usesStub: Bool = {
        #if DEBUG
        return !hasFirebaseConfig || UserDefaults.standard.bool(forKey: "AnyaStubAccount")
        #else
        return false
        #endif
    }()

    /// Call once, before anything touches Auth or Functions.
    static func configure() {
        #if canImport(FirebaseCore)
        if hasFirebaseConfig && FirebaseApp.app() == nil { FirebaseApp.configure() }
        #endif
    }

    /// Firebase is set up and in use (not the stub).
    static var usesFirebase: Bool {
        #if canImport(FirebaseCore)
        return !usesStub && FirebaseApp.app() != nil
        #else
        return false
        #endif
    }
}

// ── what the functions return ──────────────────────────────────────────────

struct EntitlementInfo: Equatable {
    enum Source: String {
        case stripe, apple, google, gift, grandfathered, comp

        /// "Your Premium is billed through …"
        var billedThrough: String {
            switch self {
            case .apple: "the App Store"
            case .google: "Google Play"
            case .stripe: "anyatennis.com"
            case .gift: "a gift"
            case .grandfathered: "an early-supporter grant"
            case .comp: "a complimentary grant"
            }
        }
    }

    var active = false
    var until: Date?
    var source: Source?
    var plan: String?                 // "a" | "m"
    var status: String?
    var currentPeriodEnd: Date?
    var cancelAtPeriodEnd = false
    var email = ""
    var manageURL: URL?
    var trialUsed = false
    var freeMatchAvailable = false
    var nextFreeAt: Date?
    var appAccountToken: UUID?

    init() {}

    init(json: [String: Any]) {
        let ent = json["entitlement"] as? [String: Any] ?? [:]
        active = ent["active"] as? Bool ?? false
        until = Self.date(ent["until"])
        source = (json["source"] as? String).flatMap(Source.init) ?? (ent["source"] as? String).flatMap(Source.init)
        plan = json["plan"] as? String
        status = json["status"] as? String
        currentPeriodEnd = Self.date(json["currentPeriodEnd"])
        cancelAtPeriodEnd = json["cancelAtPeriodEnd"] as? Bool ?? false
        email = json["email"] as? String ?? ""
        manageURL = (json["manageUrl"] as? String).flatMap(URL.init(string:))
        trialUsed = json["trialUsed"] as? Bool ?? false
        let free = json["freeMatch"] as? [String: Any] ?? [:]
        freeMatchAvailable = free["available"] as? Bool ?? false
        nextFreeAt = Self.date(free["nextFreeAt"])
        appAccountToken = (json["appAccountToken"] as? String).flatMap(UUID.init(uuidString:))
    }

    /// Unix seconds (the functions' convention); 0 and null mean none.
    static func date(_ value: Any?) -> Date? {
        guard let seconds = (value as? NSNumber)?.doubleValue, seconds > 0 else { return nil }
        return Date(timeIntervalSince1970: seconds)
    }

    var isPremium: Bool { active && (until.map { $0 > Date() } ?? true) }
}

enum ClaimResult: Equatable {
    case unlimited                    // Premium
    case free(nextFreeAt: Date?)      // this match used the free one
    case already                      // this match was claimed before (retry)
    case refused(nextFreeAt: Date?)   // no free match left

    init(json: [String: Any]) {
        let next = EntitlementInfo.date(json["nextFreeAt"])
        if json["ok"] as? Bool != true { self = .refused(nextFreeAt: next) }
        else if json["unlimited"] as? Bool == true { self = .unlimited }
        else if json["free"] as? Bool == true { self = .free(nextFreeAt: next) }
        else { self = .already }
    }

    var allowed: Bool { if case .refused = self { false } else { true } }
}

enum AccountError: LocalizedError, Equatable {
    case notConfigured
    case offline
    case signInRequired
    case belongsToAnotherAccount(maskedEmail: String)
    case purchasePending
    case unverifiedTransaction
    case message(String)

    var errorDescription: String? {
        switch self {
        case .notConfigured: "Accounts aren't set up in this build."
        case .offline: "Can't reach Anya. Check the internet connection and try again."
        case .signInRequired: "Sign in first."
        case .belongsToAnotherAccount(let email):
            "This App Store subscription belongs to another Anya account (\(email)). Sign in with that account to use it."
        case .purchasePending: "The purchase is waiting for approval. Premium starts as soon as it's approved."
        case .unverifiedTransaction: "The App Store couldn't verify this purchase."
        case .message(let text): text
        }
    }

    /// Network-shaped failures, from Functions, Auth or URLSession.
    static func isOffline(_ error: Error) -> Bool {
        if let error = error as? AccountError { return error == .offline }
        let ns = error as NSError
        if ns.domain == NSURLErrorDomain { return true }
        #if canImport(FirebaseCore)
        if ns.domain == FunctionsErrorDomain,
           let code = FunctionsErrorCode(rawValue: ns.code), [.unavailable, .deadlineExceeded].contains(code) { return true }
        #endif
        if ns.domain == "FIRAuthErrorDomain" && ns.code == 17020 { return true }   // networkError
        if let underlying = ns.userInfo[NSUnderlyingErrorKey] as? Error { return isOffline(underlying) }
        return false
    }
}

protocol AccountBackend: AnyObject {
    func getEntitlement() async throws -> EntitlementInfo
    func claimMatch(matchID: String) async throws -> ClaimResult
    func verifyAppleTransaction(jws: String) async throws
    /// Returns the store subscription the user must still cancel themselves, if any.
    func deleteAccount() async throws -> EntitlementInfo.Source?
}

// ── Firebase ────────────────────────────────────────────────────────────────

#if canImport(FirebaseCore)
final class FirebaseBackend: AccountBackend {
    private lazy var functions = Functions.functions(region: AccountConfig.region)

    private func call(_ name: String, _ data: [String: Any]? = nil) async throws -> [String: Any] {
        do {
            let result = try await functions.httpsCallable(name).call(data)
            return result.data as? [String: Any] ?? [:]
        } catch {
            throw Self.translate(error)
        }
    }

    static func translate(_ error: Error) -> Error {
        if AccountError.isOffline(error) { return AccountError.offline }
        let ns = error as NSError
        if ns.domain == FunctionsErrorDomain, let code = FunctionsErrorCode(rawValue: ns.code) {
            switch code {
            case .alreadyExists:
                let details = ns.userInfo[FunctionsErrorDetailsKey] as? [String: Any]
                return AccountError.belongsToAnotherAccount(maskedEmail: details?["maskedEmail"] as? String ?? "another account")
            case .unauthenticated: return AccountError.signInRequired
            default: return AccountError.message(ns.localizedDescription)
            }
        }
        return error
    }

    func getEntitlement() async throws -> EntitlementInfo {
        EntitlementInfo(json: try await call("getEntitlement"))
    }

    func claimMatch(matchID: String) async throws -> ClaimResult {
        ClaimResult(json: try await call("claimMatch", ["matchId": matchID, "platform": "ios"]))
    }

    func verifyAppleTransaction(jws: String) async throws {
        _ = try await call("verifyAppleTransaction", ["jws": jws])
    }

    func deleteAccount() async throws -> EntitlementInfo.Source? {
        let result = try await call("deleteAccount")
        return (result["storeSubscription"] as? String).flatMap(EntitlementInfo.Source.init)
    }
}
#endif
