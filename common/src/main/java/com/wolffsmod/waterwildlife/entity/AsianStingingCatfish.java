package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Asian stinging catfish, Kiemensackwels, poisson-chat piquant. Breathes air in ponds that have hardly any oxygen. */
public class AsianStingingCatfish extends WildFish
{
    public AsianStingingCatfish(EntityType<? extends AsianStingingCatfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ASIAN_STINGING_CATFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.asian_stinging_catfish.";
    }
}
