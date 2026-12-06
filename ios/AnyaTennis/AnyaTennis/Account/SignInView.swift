// SignInView.swift
//
// Sign in (or create an account) with Apple, Google or email. Shown as a
// sheet when a reel needs an account, from the home screen's gear, and inside
// the paywall when nobody is signed in.
import AuthenticationServices
import SwiftUI

struct SignInView: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var auth: AuthService
    /// Inside the paywall: no own header or close button.
    var embedded = false

    @State private var email = ""
    @State private var password = ""
    @State private var creating = false
    @State private var busy = false
    @State private var error: String?
    @State private var info: String?
    @State private var nonce = ""

    var body: some View {
        if embedded {
            buttons
        } else {
            ScrollView {
                HStack(alignment: .top, spacing: 32) {
                    VStack(alignment: .leading, spacing: 14) {
                        CircleIconButton(systemImage: "xmark") { model.sheet = nil }
                        Wordmark(size: 30).padding(.top, 6)
                        Text("Sign in to make your reel").font(Theme.display(28, .heavy))
                            .fixedSize(horizontal: false, vertical: true)
                        Text("One Anya account works on iPhone, Android and your computer. Free members get one match every \(AccountConfig.freeMatchDays) days; Premium makes a reel of every match.")
                            .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        Text("Your recordings stay on this iPhone. Anya only learns your email and which plan you're on.")
                            .font(.footnote).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    buttons.frame(maxWidth: 380)
                }
                .padding(24)
            }
            .scrollIndicators(.hidden)
            .background(Theme.background.ignoresSafeArea())
        }
    }

    private var buttons: some View {
        VStack(spacing: 12) {
            appleButton
            if auth.googleAvailable {
                Button { run { try await auth.signInWithGoogle() } } label: {
                    HStack(spacing: 10) {
                        Text("G").font(.title3.weight(.bold)).foregroundStyle(.blue)
                        Text("Continue with Google").font(.body.weight(.semibold))
                    }
                    .frame(maxWidth: .infinity, minHeight: 48)
                    .background(Color.white.opacity(0.09), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                }
                .buttonStyle(.plain)
            }
            HStack {
                Rectangle().fill(Theme.stroke).frame(height: 1)
                Text("or").font(.footnote).foregroundStyle(.secondary)
                Rectangle().fill(Theme.stroke).frame(height: 1)
            }
            TextField("Email", text: $email)
                .textContentType(.username).keyboardType(.emailAddress)
                .textInputAutocapitalization(.never).autocorrectionDisabled()
                .padding(12).background(Theme.field, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            SecureField(creating ? "Choose a password" : "Password", text: $password)
                .textContentType(creating ? .newPassword : .password)
                .padding(12).background(Theme.field, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            Button {
                run {
                    if creating { try await auth.createAccount(email: email, password: password) }
                    else { try await auth.signIn(email: email, password: password) }
                }
            } label: {
                Text(creating ? "Create account" : "Sign in").frame(maxWidth: .infinity)
            }
            .buttonStyle(.primary)
            .disabled(busy || email.isEmpty || password.isEmpty)
            HStack {
                Button(creating ? "Have an account? Sign in" : "New to Anya? Create an account") {
                    creating.toggle(); error = nil; info = nil
                }
                Spacer()
                if !creating {
                    Button("Forgot password?") {
                        guard email.contains("@") else { error = "Type your email first."; return }
                        Task {
                            do {
                                try await auth.sendPasswordReset(email: email)
                                info = "Check your email for a link to reset the password."
                            } catch { self.error = error.localizedDescription }
                        }
                    }
                }
            }
            .font(.footnote)
            if busy { ProgressView() }
            if let error { Text(error).font(.footnote).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true) }
            if let info { Text(info).font(.footnote).foregroundStyle(.secondary) }
            Text(LocalizedStringKey("By continuing you agree to Anya's [Terms of Use](\(AccountConfig.termsURL.absoluteString)) and [Privacy Policy](\(AccountConfig.privacyURL.absoluteString))."))
                .font(.caption).foregroundStyle(.secondary).multilineTextAlignment(.center)
        }
    }

    @ViewBuilder private var appleButton: some View {
        #if DEBUG
        if AccountConfig.usesStub {
            // The stub can't take a real Apple credential (the simulator may
            // have no Apple ID); same look, local account.
            Button { run { try await auth.stubSignIn(provider: "apple.com") } } label: {
                Label("Continue with Apple", systemImage: "apple.logo")
                    .font(.body.weight(.semibold)).foregroundStyle(.black)
                    .frame(maxWidth: .infinity, minHeight: 48)
                    .background(Color.white, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            }
            .buttonStyle(.plain)
        } else { realAppleButton }
        #else
        realAppleButton
        #endif
    }

    private var realAppleButton: some View {
        SignInWithAppleButton(.continue) { request in
            nonce = AuthService.makeNonce()
            request.requestedScopes = [.email, .fullName]
            request.nonce = AuthService.sha256(nonce)
        } onCompletion: { result in
            switch result {
            case .success(let authorization):
                let nonce = self.nonce
                run { try await auth.signInWithApple(authorization, nonce: nonce) }
            case .failure(let failure):
                if (failure as? ASAuthorizationError)?.code != .canceled { error = failure.localizedDescription }
            }
        }
        .signInWithAppleButtonStyle(.white)
        .frame(height: 48)
    }

    private func run(_ operation: @escaping () async throws -> Void) {
        busy = true
        error = nil
        info = nil
        Task {
            defer { busy = false }
            do {
                try await operation()
                await model.signedIn()
            } catch is CancellationError {
            } catch {
                self.error = error.localizedDescription
            }
        }
    }
}
