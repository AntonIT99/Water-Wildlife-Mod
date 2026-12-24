package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Chinese softshell turtle, Chinesische Weichschildkröte, trionyx de Chine. Lies in the mud and breathes through a snout like a snorkel. */
public class ChineseSoftshellTurtle extends WildFish
{
    public ChineseSoftshellTurtle(EntityType<? extends ChineseSoftshellTurtle> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CHINESE_SOFTSHELL_TURTLE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.chinese_softshell_turtle.";
    }
}
