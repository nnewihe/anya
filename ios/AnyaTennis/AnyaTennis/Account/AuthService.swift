// AuthService.swift
//
// Who is signed in. Firebase Auth (project anya-tennis-61658), the same
// accounts the desktop app and the web use, with three ways in:
//
//   Sign in with Apple   required by guideline 4.8 once Google is offered
//   Google               GoogleSignIn (already in the app for YouTube) with
//                        the Firebase iOS client, then a Firebase credential
//   email + password     with a verification email on sign-up
//
// Desktop has no Sign in with Apple, so "Use Anya on a computer" links an
// email+password credential to the account (setPassword): the user then
// signs in on the computer with their account email and that password.
//
// Deleting the account (Apple 5.1.1(v)) revokes the Sign in with Apple token
// first, as Apple asks, then calls the deleteAccount function, which removes
// the user and their data server-side.
import AuthenticationServices
import CryptoKit
import Foundation
import UIKit
#if canImport(FirebaseCore)
import FirebaseAuth
import FirebaseCore
#endif
#if canImport(GoogleSignIn)
import GoogleSignIn
#endif

struct AccountUser: Equatable, Codable {
    var uid: String
    var email: String
    /// Firebase provider ids: "apple.com", "google.com", "password".
    var providers: [String]
    /// As Google or Apple gave it; email accounts have none.
    var name: String?

    var hasPassword: Bool { providers.contains("password") }
    var signedInWith: String {
        if providers.contains("apple.com") { return "Apple" }
        if providers.contains("google.com") { return "Google" }
        return "email"
    }
}

@MainActor
final class AuthService: ObservableObject {
    @Published private(set) var user: AccountUser?

    #if canImport(FirebaseCore)
    private var listener: AuthStateDidChangeListenerHandle?
    #endif

    init() {
        #if DEBUG
        if AccountConfig.usesStub {
            user = StubBackend.shared.currentUser
            return
        }
        #endif
        #if canImport(FirebaseCore)
        guard AccountConfig.usesFirebase else { return }
        user = Auth.auth().currentUser.map(Self.accountUser)
        listener = Auth.auth().addStateDidChangeListener { [weak self] _, user in
            MainActor.assumeIsolated { self?.user = user.map(Self.accountUser) }
        }
        #endif
    }

    var isSignedIn: Bool { user != nil }

    /// Google sign-in can be offered (the Firebase config carries an iOS client).
    var googleAvailable: Bool {
        #if DEBUG
        if AccountConfig.usesStub { return true }
        #endif
        #if canImport(FirebaseCore)
        return FirebaseApp.app()?.options.clientID != nil
        #else
        return false
        #endif
    }

    // ── signing in ────────────────────────────────────────────────────────

    /// A fresh nonce for a Sign in with Apple request: the request carries
    /// its SHA-256, Firebase checks the raw value against the Apple ID token.
    static func makeNonce() -> String {
        var bytes = [UInt8](repeating: 0, count: 32)
        _ = SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes)
        return Data(bytes).base64EncodedString()
            .replacingOccurrences(of: "+", with: "-").replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "=", with: "")
    }

    static func sha256(_ text: String) -> String {
        SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    /// Finish Sign in with Apple (SignInWithAppleButton's completion).
    func signInWithApple(_ authorization: ASAuthorization, nonce: String) async throws {
        guard let credential = authorization.credential as? ASAuthorizationAppleIDCredential else {
            throw AccountError.message("Sign in with Apple didn't return an Apple ID.")
        }
        #if DEBUG
        if AccountConfig.usesStub {
            user = StubBackend.shared.signIn(email: credential.email ?? "apple-user@privaterelay.appleid.com",
                                             provider: "apple.com")
            return
        }
        #endif
        #if canImport(FirebaseCore)
        guard let data = credential.identityToken, let idToken = String(data: data, encoding: .utf8) else {
            throw AccountError.message("Sign in with Apple didn't return a token.")
        }
        let firebaseCredential = OAuthProvider.appleCredential(withIDToken: idToken, rawNonce: nonce,
                                                               fullName: credential.fullName)
        try await run { _ = try await Auth.auth().signIn(with: firebaseCredential) }
        #else
        throw AccountError.notConfigured
        #endif
    }

    #if DEBUG
    /// The stub's stand-in for a provider sign-in.
    func stubSignIn(provider: String) async throws {
        let email = provider == "apple.com" ? "apple-user@privaterelay.appleid.com" : "player@gmail.com"
        user = StubBackend.shared.signIn(email: email, provider: provider,
                                         name: provider == "google.com" ? "Sam Player" : nil)
    }
    #endif

    func signInWithGoogle() async throws {
        #if DEBUG
        if AccountConfig.usesStub {
            user = StubBackend.shared.signIn(email: "player@gmail.com", provider: "google.com", name: "Sam Player")
            return
        }
        #endif
        #if canImport(FirebaseCore) && canImport(GoogleSignIn)
        guard let clientID = FirebaseApp.app()?.options.clientID else { throw AccountError.notConfigured }
        guard let presenter = UIApplication.shared.topViewController else { return }
        // GoogleSignIn's shared instance also serves the YouTube upload, which
        // may use its own client (Info.plist GIDClientID): borrow, then restore.
        let instance = GIDSignIn.sharedInstance
        let previous = instance.configuration
        instance.configuration = GIDConfiguration(clientID: clientID)
        defer { instance.configuration = previous }
        let result: GIDSignInResult
        do {
            result = try await instance.signIn(withPresenting: presenter)
        } catch let error as NSError where error.domain == kGIDSignInErrorDomain
                                       && error.code == GIDSignInError.canceled.rawValue {
            throw CancellationError()
        }
        guard let idToken = result.user.idToken?.tokenString else {
            throw AccountError.message("Google didn't return a token.")
        }
        let credential = GoogleAuthProvider.credential(withIDToken: idToken,
                                                       accessToken: result.user.accessToken.tokenString)
        try await run { _ = try await Auth.auth().signIn(with: credential) }
        #else
        throw AccountError.notConfigured
        #endif
    }

    func signIn(email: String, password: String) async throws {
        let email = email.trimmingCharacters(in: .whitespacesAndNewlines)
        #if DEBUG
        if AccountConfig.usesStub {
            guard email.contains("@"), password.count >= 6 else { throw AccountError.message("Wrong email or password.") }
            user = StubBackend.shared.signIn(email: email, provider: "password")
            return
        }
        #endif
        #if canImport(FirebaseCore)
        try await run { _ = try await Auth.auth().signIn(withEmail: email, password: password) }
        #else
        throw AccountError.notConfigured
        #endif
    }

    /// A new email+password account, and its verification email.
    func createAccount(email: String, password: String) async throws {
        let email = email.trimmingCharacters(in: .whitespacesAndNewlines)
        #if DEBUG
        if AccountConfig.usesStub {
            guard email.contains("@") else { throw AccountError.message("That email address doesn't look right.") }
            guard password.count >= 6 else { throw AccountError.message("Use a password of at least 6 characters.") }
            user = StubBackend.shared.signIn(email: email, provider: "password")
            return
        }
        #endif
        #if canImport(FirebaseCore)
        try await run {
            let result = try await Auth.auth().createUser(withEmail: email, password: password)
            try? await result.user.sendEmailVerification()
        }
        #else
        throw AccountError.notConfigured
        #endif
    }

    func sendPasswordReset(email: String) async throws {
        #if DEBUG
        if AccountConfig.usesStub { return }
        #endif
        #if canImport(FirebaseCore)
        try await run { try await Auth.auth().sendPasswordReset(withEmail: email.trimmingCharacters(in: .whitespaces)) }
        #endif
    }

    // ── the account ───────────────────────────────────────────────────────

    /// A password for the desktop app: linked to an Apple or Google account,
    /// or changed on an email account.
    func setPassword(_ password: String) async throws {
        guard let user else { throw AccountError.signInRequired }
        guard password.count >= 8 else { throw AccountError.message("Use a password of at least 8 characters.") }
        #if DEBUG
        if AccountConfig.usesStub {
            if !user.hasPassword { self.user = StubBackend.shared.addProvider("password") }
            return
        }
        #endif
        #if canImport(FirebaseCore)
        guard let current = Auth.auth().currentUser, let email = current.email else {
            throw AccountError.message("This account has no email address to sign in with.")
        }
        try await run {
            if user.hasPassword {
                try await current.updatePassword(to: password)
            } else {
                _ = try await current.link(with: EmailAuthProvider.credential(withEmail: email, password: password))
            }
            try await current.reload()
        }
        self.user = Auth.auth().currentUser.map(Self.accountUser)
        #endif
    }

    /// The current ID token (claims included). `forceRefresh` asks Google
    /// for a new one, which picks up a changed entitlement claim.
    func idToken(forceRefresh: Bool) async throws -> String {
        guard user != nil else { throw AccountError.signInRequired }
        #if DEBUG
        if AccountConfig.usesStub { return StubBackend.shared.idToken() }
        #endif
        #if canImport(FirebaseCore)
        guard let current = Auth.auth().currentUser else { throw AccountError.signInRequired }
        do {
            return try await current.getIDTokenResult(forcingRefresh: forceRefresh).token
        } catch {
            throw AccountError.isOffline(error) ? AccountError.offline : error
        }
        #else
        throw AccountError.notConfigured
        #endif
    }

    func signOut() {
        #if DEBUG
        if AccountConfig.usesStub { StubBackend.shared.signOut(); user = nil; return }
        #endif
        #if canImport(FirebaseCore)
        try? Auth.auth().signOut()
        #endif
        user = nil
    }

    /// Before deleteAccount: revoke the Sign in with Apple token (Apple asks
    /// apps to). Needs a fresh authorization code, so Apple asks once more.
    func revokeAppleIfNeeded() async throws {
        guard user?.providers.contains("apple.com") == true else { return }
        #if DEBUG
        if AccountConfig.usesStub { return }
        #endif
        #if canImport(FirebaseCore)
        let request = ASAuthorizationAppleIDProvider().createRequest()
        request.requestedScopes = []
        let credential = try await AppleAuthorization.run(request)
        guard let data = credential.authorizationCode, let code = String(data: data, encoding: .utf8) else {
            throw AccountError.message("Sign in with Apple didn't return an authorization code.")
        }
        try await run { try await Auth.auth().revokeToken(withAuthorizationCode: code) }
        #endif
    }

    // ── internals ─────────────────────────────────────────────────────────

    #if canImport(FirebaseCore)
    private static func accountUser(_ user: User) -> AccountUser {
        AccountUser(uid: user.uid, email: user.email ?? "", providers: user.providerData.map(\.providerID),
                    name: user.displayName.flatMap { $0.isEmpty ? nil : $0 })
    }

    /// Firebase errors in words a player can act on.
    private func run(_ body: () async throws -> Void) async throws {
        do {
            try await body()
        } catch {
            let ns = error as NSError
            guard ns.domain == AuthErrorDomain, let code = AuthErrorCode(rawValue: ns.code) else { throw error }
            switch code {
            case .networkError: throw AccountError.offline
            case .wrongPassword, .invalidCredential, .userNotFound:
                throw AccountError.message("Wrong email or password.")
            case .invalidEmail: throw AccountError.message("That email address doesn't look right.")
            case .emailAlreadyInUse:
                throw AccountError.message("There's already an Anya account with that email. Sign in instead.")
            case .weakPassword: throw AccountError.message("Choose a longer password.")
            case .tooManyRequests: throw AccountError.message("Too many attempts. Wait a minute and try again.")
            case .requiresRecentLogin:
                throw AccountError.message("For your security, sign out and sign in again, then try once more.")
            case .credentialAlreadyInUse, .providerAlreadyLinked:
                throw AccountError.message("That sign-in already belongs to another Anya account.")
            default: throw AccountError.message(ns.localizedDescription)
            }
        }
    }
    #endif
}

/// One Sign in with Apple request outside SignInWithAppleButton (deletion).
@MainActor
final class AppleAuthorization: NSObject, ASAuthorizationControllerDelegate,
                                ASAuthorizationControllerPresentationContextProviding {
    private var continuation: CheckedContinuation<ASAuthorizationAppleIDCredential, Error>?
    private static var running: AppleAuthorization?

    static func run(_ request: ASAuthorizationAppleIDRequest) async throws -> ASAuthorizationAppleIDCredential {
        let delegate = AppleAuthorization()
        running = delegate
        defer { running = nil }
        return try await withCheckedThrowingContinuation { continuation in
            delegate.continuation = continuation
            let controller = ASAuthorizationController(authorizationRequests: [request])
            controller.delegate = delegate
            controller.presentationContextProvider = delegate
            controller.performRequests()
        }
    }

    nonisolated func authorizationController(controller: ASAuthorizationController,
                                             didCompleteWithAuthorization authorization: ASAuthorization) {
        MainActor.assumeIsolated {
            if let credential = authorization.credential as? ASAuthorizationAppleIDCredential {
                continuation?.resume(returning: credential)
            } else {
                continuation?.resume(throwing: AccountError.message("Sign in with Apple didn't return an Apple ID."))
            }
            continuation = nil
        }
    }

    nonisolated func authorizationController(controller: ASAuthorizationController, didCompleteWithError error: Error) {
        MainActor.assumeIsolated {
            let cancelled = (error as? ASAuthorizationError)?.code == .canceled
            continuation?.resume(throwing: cancelled ? CancellationError() : error)
            continuation = nil
        }
    }

    nonisolated func presentationAnchor(for controller: ASAuthorizationController) -> ASPresentationAnchor {
        MainActor.assumeIsolated { UIApplication.shared.activeKeyWindow ?? ASPresentationAnchor() }
    }
}

extension UIApplication {
    var activeKeyWindow: UIWindow? {
        connectedScenes.compactMap { ($0 as? UIWindowScene)?.keyWindow }.first
    }

    /// The view controller on top, to present a system sheet from.
    var topViewController: UIViewController? {
        var top = activeKeyWindow?.rootViewController
        while let presented = top?.presentedViewController { top = presented }
        return top
    }
}
