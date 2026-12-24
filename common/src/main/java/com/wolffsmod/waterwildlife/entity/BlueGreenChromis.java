package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Blue green chromis, Grüner Schwalbenschwanz, demoiselle bleu-vert. Shining green shoals above branching corals. */
public class BlueGreenChromis extends WildFish
{
    public BlueGreenChromis(EntityType<? extends BlueGreenChromis> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLUE_GREEN_CHROMIS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.blue_green_chromis.";
    }
}
