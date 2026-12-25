package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Atlantic white-spotted octopus, Weißgefleckter Krake, poulpe tacheté. Red with white spots, with very long arms, seen only at night. */
public class AtlanticWhiteSpottedOctopus extends WildFish
{
    public AtlanticWhiteSpottedOctopus(EntityType<? extends AtlanticWhiteSpottedOctopus> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ATLANTIC_WHITE_SPOTTED_OCTOPUS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.atlantic_white_spotted_octopus.";
    }
}
