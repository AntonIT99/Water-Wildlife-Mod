package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Titan triggerfish, Riesen-Drückerfisch, baliste titan. Guards its nest against divers. */
public class TitanTriggerfish extends WildFish
{
    public TitanTriggerfish(EntityType<? extends TitanTriggerfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.TITAN_TRIGGERFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.titan_triggerfish.";
    }
}
