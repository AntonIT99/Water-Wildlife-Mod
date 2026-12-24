package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Great scallop, Große Pilgermuschel, coquille Saint-Jacques. Claps its valves together and swims away. */
public class GreatScallop extends WildFish
{
    public GreatScallop(EntityType<? extends GreatScallop> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GREAT_SCALLOP;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.great_scallop.";
    }
}
