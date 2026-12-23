package com.wolffsmod.waterwildlife.mixin;

import com.mojang.blaze3d.vertex.VertexConsumer;
import com.wolffsmod.waterwildlife.aquarium.AquariumBlock;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

import net.minecraft.client.renderer.block.BlockRenderDispatcher;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.BlockAndTintGetter;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.material.FluidState;

/**
 * Leaves the water of an aquarium to the model of the block. It has to be real water for the fish and for whoever swims in it, but
 * vanilla draws all real water in the same way, and neither loader lets a block have a say in that.
 */
@Mixin(BlockRenderDispatcher.class)
public abstract class ClearWaterMixin
{
    @Inject(method = "renderLiquid", at = @At("HEAD"), cancellable = true)
    private void waterwildlife$leaveToTheAquarium(BlockPos pos, BlockAndTintGetter level, VertexConsumer consumer, BlockState blockState, FluidState fluidState, CallbackInfo info)
    {
        if (blockState.getBlock() instanceof AquariumBlock)
            info.cancel();
    }
}
