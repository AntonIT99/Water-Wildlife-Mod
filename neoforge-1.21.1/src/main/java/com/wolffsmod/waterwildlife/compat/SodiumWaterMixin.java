package com.wolffsmod.waterwildlife.compat;

import com.wolffsmod.waterwildlife.aquarium.AquariumBlock;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Pseudo;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Coerce;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

import net.minecraft.core.BlockPos;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.material.FluidState;

/** Sodium draws water by itself, so it has to be told about aquariums as well. Nothing happens where it is missing or has changed. */
@Pseudo
@Mixin(targets = "net.caffeinemc.mods.sodium.neoforge.render.FluidRendererImpl", remap = false)
public abstract class SodiumWaterMixin
{
    @Inject(method = "render", at = @At("HEAD"), cancellable = true, require = 0, remap = false)
    private void waterwildlife$leaveToTheAquarium(@Coerce Object level, BlockState blockState, FluidState fluidState, BlockPos pos, BlockPos offset, @Coerce Object collector, @Coerce Object buffers,
        CallbackInfo info)
    {
        if (blockState.getBlock() instanceof AquariumBlock)
            info.cancel();
    }
}
