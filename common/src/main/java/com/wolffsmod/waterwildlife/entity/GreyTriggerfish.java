package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Grey triggerfish, Grauer Drückerfisch, baliste commun. The only triggerfish of the French coast. */
public class GreyTriggerfish extends WildFish
{
    public GreyTriggerfish(EntityType<? extends GreyTriggerfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GREY_TRIGGERFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.grey_triggerfish.";
    }
}
