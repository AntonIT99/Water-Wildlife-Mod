package com.wolffsmod.waterwildlife.client;

import com.mojang.logging.LogUtils;
import com.wolffsmod.waterwildlife.animation.Clip;
import com.wolffsmod.waterwildlife.animation.ClipSet;
import com.wolffsmod.waterwildlife.biology.ColourVariant;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.platform.PosedModel;
import org.jetbrains.annotations.Nullable;
import org.slf4j.Logger;
import software.bernie.geckolib.cache.object.GeoBone;

import net.minecraft.client.renderer.RenderType;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.server.packs.resources.ResourceManager;

import java.io.IOException;
import java.io.Reader;
import java.util.HashMap;
import java.util.Map;

/**
 * The files named after a species, with its movements played by us instead of GeckoLib.
 *
 * <p>
 * The game builds a new renderer, and with it a new model, whenever it loads its resources again. So
 * nothing here has to be told about that.
 */
class WildFishModel<T extends WildAnimal> extends PosedModel<T>
{
    private static final Logger LOGGER = LogUtils.getLogger();

    /** For a species whose males have colours of their own; no other ever asks for it. */
    private final ResourceLocation maleTexture;
    /** Likewise for one whose young have some. */
    private final ResourceLocation youngTexture;
    private final Map<ColourVariant, ResourceLocation> variantTextures = new HashMap<>();
    private final ResourceLocation id;
    private final boolean clearSkin;
    private final ClipSet clips;
    private final float[] pose;
    /** The bones of the clips. GeckoLib may not have loaded them yet when this is built. */
    private GeoBone @Nullable [] bones;

    WildFishModel(ResourceLocation id, ResourceManager resources, boolean clearSkin)
    {
        super(id);
        this.clearSkin = clearSkin;
        this.id = id;
        this.maleTexture = buildFormattedTexturePath(id.withSuffix("_male"));
        this.youngTexture = buildFormattedTexturePath(id.withSuffix("_young"));
        this.clips = read(id.withPath(name -> "animations/entity/" + name + ".animation.json"), resources);
        this.pose = this.clips.newPose();
    }

    private static ClipSet read(ResourceLocation file, ResourceManager resources)
    {
        try (Reader reader = resources.openAsReader(file))
        {
            return ClipSet.read(reader);
        }
        catch (IOException | RuntimeException e)
        {
            LOGGER.error("Cannot read {}, its animal will not move its body", file, e);
            return ClipSet.EMPTY;
        }
    }

    @Override
    public ResourceLocation getTextureResource(T fish)
    {
        ColourVariant variant = fish.variant();
        if (variant != null)
            return this.variantTextures.computeIfAbsent(variant, one -> buildFormattedTexturePath(this.id.withSuffix("_" + one.name())));
        if (fish.isYoung())
            return this.youngTexture;
        return fish.isMale() ? this.maleTexture : super.getTextureResource(fish);
    }

    /** One can see through a jellyfish and its like, and through some skins. Blending costs more than cutting out, so all others do without. */
    @Override
    public RenderType getRenderType(T fish, ResourceLocation texture)
    {
        return this.clearSkin || fish.biology().body().isJelly() ? RenderType.entityTranslucent(texture) : super.getRenderType(fish, texture);
    }

    @Override
    protected void pose(T fish, float partialTick)
    {
        if (this.bones == null)
            this.bones = this.clips.bones().stream().map(name -> getBone(name).orElse(null)).toArray(GeoBone[]::new);
        fish.playback().pose(this.clips, fish.currentAnimation(), fish.openMouthAnimation(), fish.isMouthOpen(), fish.animationTicks(partialTick), this.pose);
        for (int i = 0; i < this.bones.length; i++)
        {
            if (this.bones[i] != null)
                move(this.bones[i], i * Clip.VALUES);
        }
    }

    private void move(GeoBone bone, int at)
    {
        var rest = bone.getInitialSnapshot();
        bone.setRotX(rest.getRotX() + this.pose[at]);
        bone.setRotY(rest.getRotY() + this.pose[at + 1]);
        bone.setRotZ(rest.getRotZ() + this.pose[at + 2]);
        bone.setPosX(this.pose[at + 3]);
        bone.setPosY(this.pose[at + 4]);
        bone.setPosZ(this.pose[at + 5]);
        bone.setScaleX(this.pose[at + 6]);
        bone.setScaleY(this.pose[at + 7]);
        bone.setScaleZ(this.pose[at + 8]);
    }
}
