package com.wolffsmod.waterwildlife.client.aquarium;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.aquarium.AquariumBlock;
import com.wolffsmod.waterwildlife.aquarium.AquariumEntity;
import com.wolffsmod.waterwildlife.aquarium.CubeBlock;
import com.wolffsmod.waterwildlife.aquarium.CubeEntity;
import com.wolffsmod.waterwildlife.aquarium.FurnishedEntity;
import com.wolffsmod.waterwildlife.registry.WildlifeBlocks;

import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.block.model.BakedQuad;
import net.minecraft.client.renderer.texture.TextureAtlasSprite;
import net.minecraft.client.resources.model.BakedModel;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.resources.ResourceLocation;
import net.minecraft.util.RandomSource;
import net.minecraft.world.inventory.InventoryMenu;
import net.minecraft.world.level.BlockGetter;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;

import java.util.ArrayList;
import java.util.List;

/**
 * What one block of an aquarium looks like among its neighbours: a frame along the edges of the whole tank and nowhere else,
 * glass on its outside, and what is in it. Vanilla would draw the water as large as the block, outside the glass and so blue that
 * small fish cannot be seen, therefore it is drawn here as well.
 */
public final class AquariumMesh
{
    /** Where the frame begins and ends, in sixteenths of a block along each axis. */
    private static final float[] GRID = {0.0F, AquariumBlock.GLASS, 16.0F - AquariumBlock.GLASS, 16.0F};
    private static final float PANE = 0.5F * AquariumBlock.GLASS;
    private static final float SURFACE = 14.0F;
    private static final float DECORATION_SCALE = 0.8F;
    /** Whole blocks become a stone on the ground. */
    private static final float STONE_SCALE = 0.45F;
    private static final float HATCH = 0.15F;
    private static final float LAMP = 0.4F;

    private final List<BakedQuad> solid = new ArrayList<>();
    private final List<BakedQuad> clear = new ArrayList<>();

    private AquariumMesh()
    {}

    /** Frame, ground and decoration, or glass and water. */
    public List<BakedQuad> quads(boolean translucent)
    {
        return translucent ? this.clear : this.solid;
    }

    public static AquariumMesh of(BlockGetter level, BlockPos pos, BlockState state)
    {
        if (state.getBlock() instanceof CubeBlock)
            return ofCube(level, pos, state);
        AquariumMesh mesh = new AquariumMesh();
        String frame = state.getBlock().builtInRegistryHolder().key().location().getPath();
        mesh.addFrame(level, pos, state, sprite(frame + "_frame"));
        mesh.addGlass(level, pos, state);
        if (state.getValue(AquariumBlock.LIT) && !AquariumBlock.isJoined(state, Direction.UP))
            mesh.addLight(state);
        if (state.getValue(AquariumBlock.FILLED))
            mesh.addWater(state);
        if (level.getBlockEntity(pos) instanceof AquariumEntity content)
            mesh.addContent(level, pos, state, content);
        return mesh;
    }

    /** The small one is drawn as a single block of the same kind that stands alone, and then made smaller. */
    private static AquariumMesh ofCube(BlockGetter level, BlockPos pos, BlockState state)
    {
        AquariumMesh whole = new AquariumMesh();
        BlockState alone = WildlifeBlocks.DARK_AQUARIUM.get().defaultBlockState();
        String frame = state.getBlock().builtInRegistryHolder().key().location().getPath().replace("small_", "");
        whole.addFrame(level, pos, alone, sprite(frame + "_frame"));
        whole.addGlass(level, pos, alone);
        if (state.getValue(CubeBlock.LIT))
            whole.addLight(alone);
        if (level.getBlockEntity(pos) instanceof CubeEntity content)
        {
            if (content.isFilled())
                whole.addWater(alone);
            whole.addContent(level, pos, alone, content);
        }
        AquariumMesh small = new AquariumMesh();
        whole.solid.forEach(quad -> small.solid.add(QuadMaker.moved(quad, CubeBlock.SCALE, CubeBlock.SCALE, 0.0F)));
        whole.clear.forEach(quad -> small.clear.add(QuadMaker.moved(quad, CubeBlock.SCALE, CubeBlock.SCALE, 0.0F)));
        return small;
    }

    private static TextureAtlasSprite sprite(String name)
    {
        ResourceLocation id = WaterWildlife.id("block/" + name);
        return Minecraft.getInstance().getTextureAtlas(InventoryMenu.BLOCK_ATLAS).apply(id);
    }

    // ---- frame

    /**
     * Whether the frame runs along the edge between two sides: where the outside of the tank bends, outwards or inwards, but not
     * where its glass goes on straight into the next block.
     */
    private static boolean hasBar(BlockGetter level, BlockPos pos, BlockState state, Direction one, Direction other)
    {
        boolean first = AquariumBlock.isJoined(state, one);
        boolean second = AquariumBlock.isJoined(state, other);
        if (first == second)
            return !first;
        BlockState next = level.getBlockState(pos.relative(first ? one : other));
        return next.getBlock() instanceof AquariumBlock && AquariumBlock.isJoined(next, first ? other : one);
    }

    /** Which of the 27 parts that the grid makes of a block are frame. */
    private static boolean[][][] frame(BlockGetter level, BlockPos pos, BlockState state)
    {
        boolean[][][] parts = new boolean[3][3][3];
        for (Direction one : Direction.values())
            for (Direction other : Direction.values())
                if (one.getAxis().ordinal() < other.getAxis().ordinal() && hasBar(level, pos, state, one, other))
                    for (int along = 0; along < 3; along++)
                    {
                        int step = along - 1;
                        int x = 1 + one.getStepX() + other.getStepX();
                        int y = 1 + one.getStepY() + other.getStepY();
                        int z = 1 + one.getStepZ() + other.getStepZ();
                        parts[isAcross(one, other, Direction.Axis.X) ? x : 1 + step][isAcross(one, other, Direction.Axis.Y) ? y : 1 + step][isAcross(one, other, Direction.Axis.Z)
                            ? z
                            : 1 + step] = true;
                    }
        return parts;
    }

    private static boolean isAcross(Direction one, Direction other, Direction.Axis axis)
    {
        return one.getAxis() == axis || other.getAxis() == axis;
    }

    private void addFrame(BlockGetter level, BlockPos pos, BlockState state, TextureAtlasSprite sprite)
    {
        boolean[][][] parts = frame(level, pos, state);
        for (int x = 0; x < 3; x++)
            for (int y = 0; y < 3; y++)
                for (int z = 0; z < 3; z++)
                {
                    if (!parts[x][y][z])
                        continue;
                    for (Direction face : Direction.values())
                    {
                        int nextX = x + face.getStepX();
                        int nextY = y + face.getStepY();
                        int nextZ = z + face.getStepZ();
                        boolean isInside = nextX >= 0 && nextX < 3 && nextY >= 0 && nextY < 3 && nextZ >= 0 && nextZ < 3;
                        if (isInside ? !parts[nextX][nextY][nextZ] : !AquariumBlock.isJoined(state, face))
                            QuadMaker.box(face, GRID[x], GRID[y], GRID[z], GRID[x + 1], GRID[y + 1], GRID[z + 1]).sprite(sprite).addTo(this.solid);
                    }
                }
    }

    // ---- glass and water

    /** Where something flat ends towards a side: at the frame or glass there, or where the next block goes on with it. */
    private static float end(BlockState state, Direction side)
    {
        return end(state, side, AquariumBlock.GLASS);
    }

    private static float end(BlockState state, Direction side, float margin)
    {
        float inset = AquariumBlock.isJoined(state, side) ? 0.0F : margin;
        return side.getAxisDirection() == Direction.AxisDirection.POSITIVE ? 16.0F - inset : inset;
    }

    private void addGlass(BlockGetter level, BlockPos pos, BlockState state)
    {
        TextureAtlasSprite glass = sprite("aquarium_glass");
        for (Direction side : Direction.values())
            if (side != Direction.UP && !AquariumBlock.isJoined(state, side))
                addPane(state, side, PANE, AquariumBlock.GLASS, 16.0F, glass, this.clear);
    }

    /** Thin lamps under the upper edge of the tank. */
    private void addLight(BlockState state)
    {
        TextureAtlasSprite lamp = sprite("aquarium_light");
        for (Direction side : Direction.Plane.HORIZONTAL)
        {
            if (AquariumBlock.isJoined(state, side))
                continue;
            float[] from = {end(state, Direction.WEST), 16.0F - AquariumBlock.GLASS, end(state, Direction.NORTH)};
            float[] to = {end(state, Direction.EAST), 16.0F - LAMP, end(state, Direction.SOUTH)};
            int axis = side.getAxis().ordinal();
            boolean isFar = side.getAxisDirection() == Direction.AxisDirection.POSITIVE;
            from[axis] = isFar ? to[axis] - LAMP : from[axis];
            to[axis] = isFar ? to[axis] : from[axis] + LAMP;
            for (Direction face : List.of(side.getOpposite(), Direction.DOWN, Direction.UP))
                QuadMaker.box(face, from[0], from[1], from[2], to[0], to[1], to[2]).sprite(lamp).unshaded().glowing().addTo(this.solid);
        }
    }

    private void addWater(BlockState state)
    {
        TextureAtlasSprite tint = sprite("aquarium_water");
        boolean isTop = !AquariumBlock.isJoined(state, Direction.UP);
        for (Direction side : Direction.Plane.HORIZONTAL)
            if (!AquariumBlock.isJoined(state, side))
                addPane(state, side, AquariumBlock.GLASS + 0.05F, AquariumBlock.GLASS, isTop ? SURFACE : 16.0F, tint, this.clear);
        if (!isTop)
            return;
        TextureAtlasSprite surface = sprite("aquarium_surface");
        for (Direction face : List.of(Direction.UP, Direction.DOWN))
            QuadMaker.box(face, end(state, Direction.WEST), SURFACE, end(state, Direction.NORTH), end(state, Direction.EAST), SURFACE, end(state, Direction.SOUTH)).sprite(surface).unshaded()
                .addTo(this.clear);
    }

    /**
     * A flat piece along one side, seen from both.
     *
     * @param inset
     *            how far it lies behind the outside of the block
     * @param margin
     *            how far it ends before the outside of the tank
     */
    private static void addPane(BlockState state, Direction side, float inset, float margin, float top, TextureAtlasSprite sprite, List<BakedQuad> quads)
    {
        float[] from = {end(state, Direction.WEST, margin), end(state, Direction.DOWN, margin), end(state, Direction.NORTH, margin)};
        float[] to = {end(state, Direction.EAST, margin), Math.min(top, end(state, Direction.UP, margin)), end(state, Direction.SOUTH, margin)};
        int axis = side.getAxis().ordinal();
        from[axis] = to[axis] = side.getAxisDirection() == Direction.AxisDirection.POSITIVE ? 16.0F - inset : inset;
        for (Direction face : List.of(side, side.getOpposite()))
            QuadMaker.box(face, from[0], from[1], from[2], to[0], to[1], to[2]).sprite(sprite).unshaded().addTo(quads);
    }

    // ---- content

    private void addContent(BlockGetter level, BlockPos pos, BlockState state, FurnishedEntity content)
    {
        BlockState ground = content.ground();
        if (!ground.isAir() && !AquariumBlock.isJoined(state, Direction.DOWN))
            for (Direction face : Direction.values())
            {
                boolean goesOn = face.getAxis().isHorizontal() && AquariumBlock.isJoined(state, face) && level.getBlockEntity(pos.relative(face)) instanceof AquariumEntity next
                    && !next.ground().isAir();
                if (!goesOn)
                    QuadMaker.box(face, end(state, Direction.WEST), PANE + 0.1F, end(state, Direction.NORTH), end(state, Direction.EAST), AquariumBlock.GROUND, end(state, Direction.SOUTH))
                        .sprite(model(ground).getParticleIcon()).addTo(this.solid);
            }
        if (content instanceof AquariumEntity tank && tank.hatch() != null)
        {
            TextureAtlasSprite hatch = sprite("aquarium_hatch");
            for (float inset : new float[]{-HATCH, AquariumBlock.GLASS + HATCH})
                addPane(state, tank.hatch(), inset, 0.0F, 16.0F, hatch, this.solid);
        }
        if (!content.decoration().isAir())
            addDecoration(level, pos, state, content.decoration());
    }

    private void addDecoration(BlockGetter level, BlockPos pos, BlockState state, BlockState decoration)
    {
        BlockState drawn = decoration;
        // Kelp has another shape where more of it grows above.
        if (decoration.is(Blocks.KELP) && level.getBlockEntity(pos.above()) instanceof AquariumEntity above && above.decoration().is(Blocks.KELP))
            drawn = Blocks.KELP_PLANT.defaultBlockState();
        boolean stands = !AquariumBlock.isJoined(state, Direction.DOWN);
        float bottom = stands ? AquariumBlock.GROUND : 0.0F;
        float wide = Block.isShapeFullBlock(decoration.getShape(level, pos)) ? STONE_SCALE : DECORATION_SCALE;
        float high = decoration.is(Blocks.KELP) ? (16.0F - bottom) / 16.0F : wide;
        BakedModel model = model(drawn);
        RandomSource random = RandomSource.create(42L);
        for (Direction side : Direction.values())
            for (BakedQuad quad : model.getQuads(drawn, side, random))
                this.solid.add(QuadMaker.moved(quad, wide, high, bottom));
        for (BakedQuad quad : model.getQuads(drawn, null, random))
            this.solid.add(QuadMaker.moved(quad, wide, high, bottom));
    }

    private static BakedModel model(BlockState state)
    {
        return Minecraft.getInstance().getBlockRenderer().getBlockModel(state);
    }
}
