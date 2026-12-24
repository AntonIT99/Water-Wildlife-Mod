package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Clown triggerfish, Leoparden-Drückerfisch, baliste clown. Black with large white spots and a yellow mouth. */
public class ClownTriggerfish extends WildFish
{
    public ClownTriggerfish(EntityType<? extends ClownTriggerfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CLOWN_TRIGGERFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.clown_triggerfish.";
    }
}
