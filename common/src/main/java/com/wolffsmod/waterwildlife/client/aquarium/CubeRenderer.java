package com.wolffsmod.waterwildlife.client.aquarium;

import com.mojang.blaze3d.vertex.PoseStack;
import com.wolffsmod.waterwildlife.aquarium.AquariumBlock;
import com.wolffsmod.waterwildlife.aquarium.CubeBlock;
import com.wolffsmod.waterwildlife.aquarium.CubeEntity;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.platform.StackData;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import org.jetbrains.annotations.Nullable;

import net.minecraft.client.renderer.MultiBufferSource;
import net.minecraft.client.renderer.blockentity.BlockEntityRenderer;
import net.minecraft.client.renderer.blockentity.BlockEntityRendererProvider;
import net.minecraft.client.renderer.entity.EntityRenderDispatcher;
import net.minecraft.util.Mth;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.Level;

import java.util.Map;
import java.util.WeakHashMap;

/** Draws the fish of a small aquarium, which swims to and fro in it. It is no animal of the world, only a picture of one. */
public final class CubeRenderer implements BlockEntityRenderer<CubeEntity>
{
    /** How long it swims in one direction, in ticks, and which part of that it needs to turn round. */
    private static final float LEG = 90.0F;
    private static final float TURNING = 0.25F;
    private static final float DEPTH = 0.55F;
    private static final float BOBBING = 0.03F;

    private final EntityRenderDispatcher dispatcher;
    /** What was drawn last for each block. Forgotten with the block. */
    private final Map<CubeEntity, Picture> pictures = new WeakHashMap<>();

    public CubeRenderer(BlockEntityRendererProvider.Context context)
    {
        this.dispatcher = context.getEntityRenderer();
    }

    private record Picture(ItemStack bucket, @Nullable WildAnimal fish)
    {}

    @Override
    public void render(CubeEntity cube, float partialTick, PoseStack pose, MultiBufferSource buffers, int light, int overlay)
    {
        WildAnimal fish = fish(cube);
        if (fish == null)
            return;
        // Every block at its own time, or a shelf full of them would swim in step.
        long own = Math.floorMod(cube.getBlockPos().asLong() * 31L, 1000L);
        long ticks = fish.level().getGameTime() + own;
        fish.tickCount = (int) (ticks % Integer.MAX_VALUE);
        float time = ticks % (long) (100 * LEG) + partialTick;
        float leg = time / LEG;
        float within = leg - Mth.floor(leg);
        float turned = Mth.clamp((within - 1.0F + TURNING) / TURNING, 0.0F, 1.0F);
        boolean isBack = Mth.floor(leg) % 2 != 0;
        float yaw = own % 360 + (isBack ? 180.0F : 0.0F) + 180.0F * turned * turned * (3.0F - 2.0F * turned);

        double inside = CubeBlock.SCALE * (1.0 - 2.0 * AquariumBlock.GLASS / 16.0);
        double free = 0.4 * Math.max(0.0, inside - fish.bodyLength());
        double along = free * (isBack ? 1.0 : -1.0) * Mth.cos(Mth.PI * Math.min(1.0F, within / (1.0F - TURNING))) * -1.0;
        // Along the direction of its first leg.
        double heading = Math.toRadians(own % 360);
        double height = CubeBlock.SCALE * DEPTH + BOBBING * Mth.sin(time * 0.05F) - 0.5 * fish.getBbHeight();
        face(fish, yaw);
        pose.pushPose();
        pose.translate(0.5 + Math.sin(heading) * along, height, 0.5 - Math.cos(heading) * along);
        this.dispatcher.setRenderShadow(false);
        this.dispatcher.render(fish, 0.0, 0.0, 0.0, 0.0F, partialTick, pose, buffers, light);
        this.dispatcher.setRenderShadow(true);
        pose.popPose();
    }

    @Nullable
    private WildAnimal fish(CubeEntity cube)
    {
        Level level = cube.getLevel();
        if (level == null)
            return null;
        Picture last = this.pictures.get(cube);
        if (last == null || last.bucket() != cube.fish())
        {
            last = new Picture(cube.fish(), create(level, cube.fish()));
            this.pictures.put(cube, last);
        }
        return last.fish();
    }

    @Nullable
    private static WildAnimal create(Level level, ItemStack bucket)
    {
        WildSpecies species = CubeEntity.species(bucket);
        WildAnimal fish = species == null ? null : species.type().get().create(level);
        if (fish == null)
            return null;
        fish.loadFromBucketTag(StackData.bucketData(bucket));
        fish.showInBook();
        return fish;
    }

    private static void face(WildAnimal fish, float yaw)
    {
        fish.setYRot(yaw);
        fish.yRotO = yaw;
        fish.yBodyRot = yaw;
        fish.yBodyRotO = yaw;
        fish.yHeadRot = yaw;
        fish.yHeadRotO = yaw;
    }
}
