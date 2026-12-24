package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common stingray, Gewöhnlicher Stechrochen, pastenague commune. Lies in the sand by day, only its eyes showing. */
public class CommonStingray extends WildFish
{
    public CommonStingray(EntityType<? extends CommonStingray> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_STINGRAY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_stingray.";
    }
}
