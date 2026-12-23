package com.wolffsmod.waterwildlife.compat;

import com.wolffsmod.waterwildlife.aquarium.AquariumBlock;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Pseudo;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Coerce;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

import net.minecraft.core.BlockPos;
import net.minecraft.world.level.BlockGetter;
import net.minecraft.world.level.material.FluidState;

/** Embeddium draws water by itself, so it has to be told about aquariums as well. Nothing happens where it is missing or has changed. */
@Pseudo
@Mixin(targets = "me.jellysquid.mods.sodium.client.render.chunk.compile.pipeline.FluidRenderer", remap = false)
public abstract class EmbeddiumWaterMixin
{
    /** The level is taken as any object: Mixin fails on comparing its class, one of whose interfaces is missing. */
    @Inject(method = "render", at = @At("HEAD"), cancellable = true, require = 0, remap = false)
    private void waterwildlife$leaveToTheAquarium(@Coerce Object level, FluidState fluidState, BlockPos pos, BlockPos offset, @Coerce Object buffers, CallbackInfo info)
    {
        if (level instanceof BlockGetter blocks && blocks.getBlockState(pos).getBlock() instanceof AquariumBlock)
            info.cancel();
    }
}
