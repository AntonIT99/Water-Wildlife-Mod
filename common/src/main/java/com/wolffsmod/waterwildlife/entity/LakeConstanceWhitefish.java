package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Lake Constance whitefish, Bodenseefelchen, corégone du lac de Constance. Silver shoals in the open water of deep lakes. */
public class LakeConstanceWhitefish extends WildFish
{
    public LakeConstanceWhitefish(EntityType<? extends LakeConstanceWhitefish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LAKE_CONSTANCE_WHITEFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.lake_constance_whitefish.";
    }
}
