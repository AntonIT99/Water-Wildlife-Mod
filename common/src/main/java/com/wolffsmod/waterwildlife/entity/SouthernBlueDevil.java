package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Southern blue devil, Südlicher Blauteufel, diable bleu du Sud. Lives for decades around the same cave. */
public class SouthernBlueDevil extends WildFish
{
    public SouthernBlueDevil(EntityType<? extends SouthernBlueDevil> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SOUTHERN_BLUE_DEVIL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.southern_blue_devil.";
    }
}
