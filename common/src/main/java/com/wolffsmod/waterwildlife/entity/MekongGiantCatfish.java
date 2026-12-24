package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Mekong giant catfish, Mekong-Riesenwels, silure géant du Mékong. A toothless giant that grazes on algae. */
public class MekongGiantCatfish extends WildFish
{
    public MekongGiantCatfish(EntityType<? extends MekongGiantCatfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MEKONG_GIANT_CATFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.mekong_giant_catfish.";
    }
}
