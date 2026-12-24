package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Great crested newt, Kammmolch, triton crêté. A large dark newt whose male grows a jagged crest. */
public class GreatCrestedNewt extends WildFish
{
    public GreatCrestedNewt(EntityType<? extends GreatCrestedNewt> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GREAT_CRESTED_NEWT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.great_crested_newt.";
    }
}
