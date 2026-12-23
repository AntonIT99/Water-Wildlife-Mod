package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Black-faced blenny, Gelber Spitzkopfschleimfisch, triptérygion jaune. Sits on the rock; males guard the eggs. */
public class BlackFacedBlenny extends WildFish
{
    public BlackFacedBlenny(EntityType<? extends BlackFacedBlenny> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLACK_FACED_BLENNY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.black_faced_blenny.";
    }
}
