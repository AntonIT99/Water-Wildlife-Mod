package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common cuttlefish, Gewöhnlicher Tintenfisch, seiche commune. Lies buried in sand by day and hunts at night. */
public class CommonCuttlefish extends WildFish
{
    public CommonCuttlefish(EntityType<? extends CommonCuttlefish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_CUTTLEFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_cuttlefish.";
    }
}
