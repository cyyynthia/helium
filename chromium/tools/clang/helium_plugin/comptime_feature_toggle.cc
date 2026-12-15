// Copyright 2026 The Helium Authors
// You can use, redistribute, and/or modify this source code under
// the terms of the GPL-3.0 license that can be found in the LICENSE file.

#include "comptime_feature_toggle.h"

#include "llvm/Demangle/Demangle.h"
#include "llvm/IR/Analysis.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Value.h"
#include <llvm/IR/InstrTypes.h>
#include <llvm/IR/Instruction.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Transforms/Utils/Local.h>

namespace helium {

namespace {

static constexpr char kFeatureListIsEnabledQualifiedName[] = "base::FeatureList::IsEnabled";

static constexpr char kFeatureListGetStateIfOverriddenQualifiedName[] = "base::FeatureList::GetStateIfOverridden";

static constexpr char kFeatureListIsFeatureOverriddenQualifiedName[] = "base::FeatureList::IsFeatureOverridden";

static const std::unordered_set<std::string> kForceEnabledFeatures = {
};

static const std::unordered_set<std::string> kForceDisabledFeatures = {
    "Glic",
    "Geic",
    "Indigo",
    "Compose",
    "EnableGapis",
    "LensStandalone",
    "LensOverlay",
    "LiveCaptionOnDeviceTranslation",
    "LiveCaptionOnDeviceTranslationEnglishOnly",
    "LiveTranslateTimeGating",
    "ServiceWorkerPaymentApps",
    "WebPayments",
    "WebPaymentsExperimentalFeatures",
    "WebPaymentsSingleAppUiSkip",
    "WebPaymentsJustInTimePaymentApp",
    "AppStoreBilling",
    "EnforcePrivacySandboxAttestations",
    "DefaultAllowPrivacySandboxAttestations",
    "RelatedWebsiteSetsUi",
    "PrivacySandboxAdPrivacyUxDeprecation",
    "PrivateAi",
    "PrivateInsightsFeature",
    "EnablePrivateVerificationTokens",
    "WalletApiPrivatePassesEnabled",
    "WalletApiPrivatePassesConsent",
    "WalletablePassDetection",
    "WalletablePassSave",
    "EmailVerificationProtocol",
    "WebIdentityDigitalCredentials",
    "WebIdentityDigitalCredentialsCreation",
    "ArtificialUIDelay",
    "PrivacySandboxAdsAPIsOverride",
    "DigitalGoodsApi",
};

static Value* CreateEmptyOptionalBoolean(LLVMContext& ctx) {
	auto* int8 = Type::getInt8Ty(ctx);
	auto* opt = StructType::create({int8, int8});
	return ConstantStruct::get(opt, ConstantInt::get(int8, 0), ConstantInt::get(int8, 0));
}

enum FunctionPatchKind {
	kIsEnabled,
	kGetStateIfOverridden,
	kIsFeatureOverridden,
	kOther,
};

static FunctionPatchKind ClassifyFunction(const Function& F) {
	auto raw_name = F.getName();

	// Cheap pre-filter
	if (!raw_name.contains("FeatureList")) return kOther;

	auto demangled_name  = demangle(raw_name);

	if (demangled_name.starts_with(kFeatureListIsEnabledQualifiedName)) {
		return kIsEnabled;
	}

	if (demangled_name.starts_with(kFeatureListGetStateIfOverriddenQualifiedName)) {
		return kGetStateIfOverridden;
	}

	if (demangled_name.starts_with(kFeatureListIsFeatureOverriddenQualifiedName)) {
		return kIsFeatureOverridden;
	}

	return kOther;
}

static std::optional<bool> GetFeatureToggle(std::string feature) {
	if (kForceEnabledFeatures.contains(feature)) return true;
	if (kForceDisabledFeatures.contains(feature)) return false;
	return std::nullopt;
}

static std::optional<StringRef> ExtractFeature(Value* V) {
	if (auto* LI = dyn_cast<LoadInst>(V)) {
		V = LI->getPointerOperand();
	}

	uint64_t offset = 0;
	if (auto* CE = dyn_cast<ConstantExpr>(V)) {
		if (CE->getOpcode() == Instruction::GetElementPtr) {
			V = CE->getOperand(0);
			if (auto* O = dyn_cast<ConstantInt>(CE->getOperand(1))) {
				offset = O->getZExtValue();
			}
		}
	}

	auto* GV = dyn_cast<GlobalVariable>(V);
	if (!GV || !GV->isConstant() || !GV->hasInitializer()) return std::nullopt;

	if (auto* ST = dyn_cast<StructType>(GV->getValueType())) {
		// Either a struct passed directly, or a sneaky alias to the struct's 1st element
        // Both are technically equivalent since they point to the same address.
		if (ST->getNumElements() == 0 || !ST->getElementType(0)->isPointerTy()) return std::nullopt;
		return ExtractFeature(GV->getInitializer()->getAggregateElement(0u));
	}

	auto* CDA = dyn_cast<ConstantDataArray>(GV->getInitializer());
	if (!CDA || !CDA->isString()) return std::nullopt;

	StringRef S = CDA->getAsString().substr(offset);
	if (!S.empty() && S.back() == '\0') S = S.drop_back();
	return S;
}

static std::optional<StringRef> ExtractFeatureFromStruct(CallBase* CB) {
	return ExtractFeature(CB->getArgOperand(0));
}

static std::optional<StringRef> ExtractFeatureFromString(CallBase* CB) {
	// 1st arg is `this`, 2nd arg is a fat pointer unwrap as 2 discrete args; the string pointer and the string length
    // We ignore the string length here because the IR holds that information already, and we'll never have truncated views
    // ABI for that is weird at times though so we assume it can be in any order, which is more robust.
    Value* arg1 = CB->getArgOperand(1);
    Value* str = arg1->getType()->isPointerTy() ? arg1 : CB->getArgOperand(2);
	return ExtractFeature(str);
}

}

PreservedAnalyses ComptimeFeatureToggle::run(Module& M, ModuleAnalysisManager&) {
    SmallVector<std::pair<CallBase*, Value*>> Worklist;
    auto& ctx = M.getContext();

    for (Function& F : M) {
        auto kind = ClassifyFunction(F);
        if (kind == kOther) continue;

        for (auto* U : F.users()) {
            if (auto* CB = dyn_cast<CallBase>(U)) {
                if (CB->arg_size() <= (kind == kIsFeatureOverridden ? 2 : 0)) continue; // just in case

                auto feature = kind == kIsFeatureOverridden ? ExtractFeatureFromString(CB) : ExtractFeatureFromStruct(CB);
                if (!feature.has_value()) continue;

                auto toggle = GetFeatureToggle(feature->str());
                if (!toggle.has_value()) continue;

                Value* replacement;
                switch (kind) {
                    case kIsEnabled:
                        replacement = ConstantInt::getBool(ctx, *toggle);
                        break;
                    case kGetStateIfOverridden:
                        replacement = ConstantInt::get(F.getReturnType(), 0);
                        break;
                    case kIsFeatureOverridden:
                        replacement = ConstantInt::getFalse(ctx);
                        break;
                    case kOther:
                        llvm_unreachable("already handled");
                }


                if (F.getReturnType() != replacement->getType()) {
                    errs() << "ComptimeFeatureToggle// BADTYPE [E: ";
                    F.getReturnType()->print(errs());
                    errs() << "] [A: ";
                    replacement->getType()->print(errs());
                    errs() << "]\n";
                }

                if (F.getReturnType() != replacement->getType()) continue; // just in case...
                Worklist.emplace_back(CB, replacement);
            }
        }
    }

    if (Worklist.empty()) return PreservedAnalyses::all();

    for (auto [CB, R] : Worklist) {
        if (auto* II = dyn_cast<InvokeInst>(CB))
            CB = changeToCall(II);

        CB->replaceAllUsesWith(R);
        CB->eraseFromParent();
    }

    return PreservedAnalyses::none();
}

}
